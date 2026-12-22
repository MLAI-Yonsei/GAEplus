"""Train standalone Table 2 dictionaries on streamed activation pairs."""

import math

import torch
from torch.nn import functional as F

from .dictionaries import topk


def _initialize(x, y, width, transcoder, method, seed, base):
    dim = x.shape[1]
    if base is not None:
        if "W_enc" not in base or base["W_enc"].ndim != 2:
            raise ValueError("Expected a matrix W_enc in the base dictionary")
        n = base["W_enc"].shape[1]
        shapes = {"W_enc": (dim, n), "W_dec": (n, dim), "b_enc": (n,), "b_dec": (dim,)}
        if transcoder:
            shapes["b_dec_out"] = (dim,)
        if set(base) != set(shapes) or n < (1 if transcoder else 32):
            raise ValueError("Base dictionary does not match the requested architecture")
        for key, shape in shapes.items():
            tensor = base[key]
            if tensor.shape != shape or tensor.device != x.device or tensor.dtype != torch.float32:
                raise ValueError(
                    f"Expected base {key} with shape {shape} and float32 on {x.device}"
                )
        if method == "Finetune":
            if n != width:
                raise ValueError("Finetune width must match the base dictionary")
            return {k: t.detach().clone().requires_grad_() for k, t in base.items()}

    rng = torch.Generator(device=x.device).manual_seed(seed)
    enc = torch.nn.init.kaiming_uniform_(x.new_empty(dim, width), generator=rng)
    dec = torch.nn.init.kaiming_uniform_(x.new_empty(width, dim), generator=rng)
    state = {"W_enc": enc, "W_dec": F.normalize(dec, dim=1), "b_enc": x.new_zeros(width)}
    biases = {"b_dec": x}
    if transcoder:
        biases["b_dec_out"] = y
    for key, values in biases.items():
        if method == "SAEBoost":
            state[key] = base[key].detach().clone()
        else:
            state[key] = values.mean(0) if len(values) > 1 else values.new_zeros(dim)
    for key, value in state.items():
        value.requires_grad_(method != "SAEBoost" or key not in biases)
    return state


def _schedule(method, step, total, width):
    """Return the LR multiplier and the per-example BatchTopK budget."""
    if total is None:
        return 1.0, 5
    if method in ("Pretrain", "Retrain"):
        return min(1.0, (step + 1) / min(5000, total)), 5
    if method == "SAEBoost":
        warmup = total // 10
        if step < warmup:
            return step / warmup, round(width - (width - 5) * step / warmup)
    else:
        warmup = max(1, total // 20)
        if step < warmup:
            return (step + 1) / warmup, 5
    return (total - step) / (total - warmup), 5


def _relative_error(error, target):
    return (error.square().sum(1) / target.square().sum(1).clamp_min(1e-8)).mean()


def _loss(state, x, y, transcoder, l1, inactive, frozen, k):
    bias = "b_dec_out" if transcoder else "b_dec"
    if frozen is not None:
        with torch.no_grad():
            pre = (x - frozen["b_dec"]) @ frozen["W_enc"] + frozen["b_enc"]
            code = pre.relu() if transcoder else topk(pre, 32)
            y = y - (code @ frozen["W_dec"] + frozen[bias])
            del pre, code

    pre = (x - state["b_dec"]) @ state["W_enc"] + state["b_enc"]
    decoder = state["W_dec"]
    if frozen is not None:
        code = topk(pre.flatten(), k * len(x)).view_as(pre) if k < pre.shape[1] else pre.relu()
    else:
        code = pre.relu() if transcoder else topk(pre, 32)
    error = y - (code @ decoder + state[bias])
    if frozen is None and transcoder:
        return _relative_error(error, y) + l1 * code.sum(1).mean()

    # BatchTopK tracks positive dense activations. Top-32 tracks selected features.
    with torch.no_grad():
        fired = (pre if frozen is not None else code).amax(0) > 0
        inactive.add_(1).masked_fill_(fired, 0)
        dead = inactive >= (10 if frozen is not None else 5001)
    loss = error.square().mean() if frozen is not None else _relative_error(error, y)
    if dead.any():
        dead_pre = pre[:, dead]
        limit = 512 if frozen is not None else 32
        aux = topk(dead_pre, min(limit, dead_pre.shape[1])) @ decoder[dead]
        if frozen is not None:
            loss = loss + (aux - error).square().mean() / 32
        else:
            loss = loss + _relative_error(aux - error.detach(), error.detach()) / 32
    return loss


@torch.inference_mode(False)
@torch.enable_grad()
def fit_dictionary(
    batches, *, method, transcoder, width, lr, l1, seed, base=None, total_steps=None
):
    """Take one optimizer step per (input, target) pair and return float32 CPU weights.

    Supply total_steps to schedule the learning rate and BatchTopK warmup.
    Without it the learning rate and sparsity budget stay fixed.
    """
    if method not in ("Pretrain", "Finetune", "Retrain", "SAEBoost"):
        raise ValueError(f"Unknown training method {method}")
    if (base is None) != (method == "Pretrain"):
        raise ValueError("Provide a base dictionary for every method except Pretrain")
    residual = method == "SAEBoost"
    minimum = 5 if residual else (1 if transcoder else 32)
    if not isinstance(width, int) or width < minimum:
        raise ValueError(f"Dictionary width must be at least {minimum}")
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(l1) or l1 < 0:
        raise ValueError("Expected finite lr > 0 and l1 >= 0")
    if total_steps is not None and (not isinstance(total_steps, int) or total_steps < 1):
        raise ValueError("total_steps must be a positive integer")

    state = None
    for step, (x, y) in enumerate(batches):
        if total_steps is not None and step >= total_steps:
            raise ValueError("More batches than total_steps")
        if not torch.is_tensor(x) or not torch.is_tensor(y):
            raise ValueError("Both input and target must be tensors")
        if x.ndim != 2 or not x.numel() or x.shape != y.shape or x.device != y.device:
            raise ValueError("Expected matching nonempty [batch, dim] input and target tensors")
        x, y = x.detach().float(), y.detach().float()
        if x.is_inference():
            x = x.clone()
        if state is None:
            state = _initialize(x, y, width, transcoder, method, seed, base)
            params = [t for t in state.values() if t.requires_grad]
            if residual:
                optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=0)
            else:
                optimizer = torch.optim.Adam(params, lr=lr)
            inactive = torch.zeros(width, device=x.device, dtype=torch.long)
        if x.shape[1:] != state["b_dec"].shape or x.device != state["b_dec"].device:
            raise ValueError("All batches must have the same feature dimension and device")

        scale, k = _schedule(method, step, total_steps, width)
        optimizer.param_groups[0]["lr"] = lr * scale
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(state, x, y, transcoder, l1, inactive, base if residual else None, k)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite training loss at step {step + 1}")
        loss.backward()
        if transcoder and not residual:
            with torch.no_grad():
                w = state["W_dec"]
                # Remove the radial gradient before constraining each decoder row to unit norm.
                w.grad.addcmul_(w, (w.grad * w).sum(1, keepdim=True), value=-1)
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        if transcoder and not residual:
            with torch.no_grad():
                F.normalize(w, dim=1, out=w)
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == total_steps:
            print(
                f"{method} step={step + 1} loss={loss.item():.6g} lr={lr * scale:.4g}", flush=True
            )

    if state is None or (total_steps is not None and step + 1 != total_steps):
        raise ValueError("Insufficient training batches")
    return {key: value.detach().cpu().contiguous() for key, value in state.items()}
