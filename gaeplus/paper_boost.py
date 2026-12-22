"""Table 2 SAEBoost fits on one 128-row adaptation subset at a time."""

import math

import torch

from .dictionaries import topk


def boost_params(model):
    """Table 2 counts repeated activation pairs and completes the last batch."""
    if model not in ("gpt2_tc", "gpt2_sae", "pythia_tc", "pythia_sae"):
        raise ValueError(f"Unsupported Table 2 model {model}")
    tc = model.endswith("_tc")
    batch_size = 256 if tc else 4096
    tokens = 100_000_000
    steps = math.ceil(tokens / batch_size)
    # The original trainer rounded 1,024 up to a multiple of the input dimension.
    dim = 768 if model.startswith("gpt2") else 2048
    return {
        "tokens": tokens,
        "steps": steps,
        "horizon": steps,
        "lr": 2e-5 if tc else 3e-4,
        "width": math.ceil(1024 / dim) * dim,
        "seed": 2026,
        "sampling": "buffer",
        "buffer_batches": 128,
        "batch_size": batch_size,
        "schedule": "linear",
        "warm": 0.1,
        "dense": 0.1,
        "k": 5,
    }


def _schedule(hp, step):
    """LR and BatchTopK at zero-based step, including a possible zero-LR first step."""
    horizon = hp["horizon"]
    warm = int(horizon * hp["warm"])
    dense = int(horizon * hp["dense"])
    scale = 1.0
    if hp["schedule"] == "linear":
        scale = step / warm if step < warm else (horizon - step) / (horizon - warm)
    elif hp["schedule"] != "constant":
        raise ValueError(f"Unknown schedule {hp['schedule']}")
    k = hp["k"]
    if step < dense:
        k = round(hp["width"] - (hp["width"] - k) * (step / dense))
    return hp["lr"] * scale, k


def _initialize(x, hp, base, tc, rng):
    def draw(shape):
        return torch.nn.init.kaiming_uniform_(x.new_empty(shape), generator=rng)

    # The buffered runs seeded before constructing the base module and loading
    # its weights. Subset fits reseeded immediately before residual construction.
    if hp["sampling"] == "buffer":
        draw(base["W_enc"].shape)
        draw(base["W_dec"].shape)
    dim, width = x.size(1), hp["width"]
    enc = draw((dim, width))
    dec = draw((width, dim))
    dec.div_(dec.norm(dim=1, keepdim=True))
    state = {
        "W_enc": enc.requires_grad_(),
        "b_enc": x.new_zeros(width, requires_grad=True),
        "W_dec": dec.requires_grad_(),
        "b_dec": x.new_zeros(dim),
    }
    if tc:
        state["b_dec_out"] = x.new_zeros(dim)
    return state


@torch.no_grad()
def _target(x, y, base, tc):
    pre = torch.einsum("bi,ij->bj", x - base["b_dec"], base["W_enc"]) + base["b_enc"]
    z = pre.relu() if tc else topk(pre, 32)
    output = torch.einsum("bi,ij->bj", z, base["W_dec"]) + base["b_dec_out" if tc else "b_dec"]
    return y - output


def _batches(x, y, base, tc, hp, rng):
    size = hp["batch_size"]
    if hp["sampling"] == "buffer":
        from .paper_fit import ShuffleBuffer

        buffer = ShuffleBuffer(size, buffer_batches=hp["buffer_batches"], seed=hp["seed"])
        for _ in range(hp["steps"]):
            ids = next(buffer).to(x.device)
            xb = x[ids]
            yield xb, _target(xb, y[ids], base, tc)
    elif hp["sampling"] == "subset":
        # Compute the base reconstruction once, before minibatching. For
        # full-batch fits the input order never changes.
        target = _target(x, y, base, tc)
        per_epoch = len(x) // size
        for step in range(hp["steps"]):
            if per_epoch == 1:
                yield x, target
            else:
                if step % per_epoch == 0:
                    order = torch.randperm(len(x), device=x.device, generator=rng).view(
                        -1, size
                    )
                ids = order[step % per_epoch]
                yield x[ids], target[ids]
    else:
        raise ValueError(f"Unknown sampling method {hp['sampling']}")


def _loss(state, x, target, k, inactive):
    dense = (x @ state["W_enc"] + state["b_enc"]).relu()
    code = topk(dense.flatten(), k * len(x)).view_as(dense)
    output = code @ state["W_dec"]
    loss = (output - target).square().mean(-1).mean()
    with torch.no_grad():
        inactive.add_(1).masked_fill_(dense.sum(0) > 0, 0)
        dead = inactive >= 10
        count = int(dead.sum())
    if count:
        # The auxiliary target retains its gradient through the main decoder.
        aux = topk(dense[:, dead], min(512, count)) @ state["W_dec"][dead]
        loss = loss + (aux - (target - output)).square().mean() / 32
    return loss


@torch.inference_mode(False)
@torch.enable_grad()
def fit_boost(model, x, y, base):
    """Fit only the bias-free residual dictionary. Return float32 CPU tensors."""
    hp = boost_params(model)
    tc = model.endswith("_tc")
    if x.ndim != 2 or len(x) != 128 or x.shape != y.shape or x.device != y.device:
        raise ValueError("Expected matching [128, dim] input and target tensors")
    x, y = x.detach().float().clone(), y.detach().float().clone()
    if not tc and not torch.equal(x, y):
        raise ValueError("SAE targets must equal inputs")
    if tc != ("b_dec_out" in base):
        raise ValueError("Fixed dictionary architecture does not match the model")
    rng = torch.Generator(device=x.device).manual_seed(hp["seed"])
    state = _initialize(x, hp, base, tc, rng)
    params = [v for v in state.values() if v.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=hp["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    inactive = x.new_zeros(hp["width"])
    for step, (xb, target) in enumerate(_batches(x, y, base, tc, hp, rng)):
        lr, k = _schedule(hp, step)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad()
        loss = _loss(state, xb, target, k, inactive)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite SAEBoost loss at step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 1000 == 0 or step + 1 == hp["steps"]:
            print(
                f"SAEBoost step={step + 1} loss={loss.item():.6g} lr={lr:.4g} k={k}", flush=True
            )
    return {name: value.detach().cpu().contiguous() for name, value in state.items()}
