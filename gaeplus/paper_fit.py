"""Full-width Finetune and Retrain protocols for the Table 2 adaptation sets."""

import math

import numpy as np
import torch

from .dictionaries import topk
from .training import _relative_error


def paper_config(method, model, dataset):
    """Return the recorded settings, including the complete final minibatch."""
    if method not in ("Finetune", "Retrain"):
        raise ValueError(f"Unsupported full-width method {method}")
    if model not in ("gpt2_tc", "pythia_tc", "gpt2_sae", "pythia_sae"):
        raise ValueError(f"Unsupported Table 2 model {model}")
    medical = dataset in ("MedQA", "MedQuAD", "MedRedQA")
    if not medical and dataset not in ("FineWeb", "Edgar", "HaluEval"):
        raise ValueError(f"Unsupported Table 2 dataset {dataset}")
    sae = model.endswith("_sae")
    gpt2 = model.startswith("gpt2")
    finetune = method == "Finetune"
    tokens = 5_000_000 if finetune else 100_000_000
    batch_size = 4096 if sae else 256
    schedule = "cosineannealingwarmup" if sae else "constantwithwarmup"
    return {
        "seed": 2026,
        "dim": 768 if gpt2 else 2048,
        "width": 24576 if gpt2 else 65536,
        "batch_size": batch_size,
        "buffer_batches": 64 if model == "pythia_tc" and medical else 128,
        "tokens": tokens,
        "total_steps": math.ceil(tokens / batch_size),
        "lr": 3e-4 if sae else 2e-5,
        "schedule": "linearwarmupdecay" if finetune else schedule,
        "warmup_steps": (tokens // batch_size) // 20 if finetune else 5000,
        "bias_init": "fixed_checkpoint" if finetune else ("geometric_median" if sae else "mean"),
        "reconstruction": "canonical_nmse" if sae else "target_l2_mean",
        # Top-32 makes the checkpoint's stored SAE L1 coefficient (0.00014) inactive.
        "l1": 0.0 if sae else (6e-5 if gpt2 else 2e-5),
    }


class ShuffleBuffer:
    """Cycle 128 paired rows, shuffling row IDs instead of copying activations."""

    def __init__(self, batch_size, buffer_batches=128, seed=2026):
        self.batch_size = batch_size
        # Each cache read processes 32 windows of 128 tokens per buffer batch.
        self.half = 32 * 128 * (buffer_batches // 2)
        if not self.half or self.half % batch_size:
            raise ValueError("A half buffer must contain whole training batches")
        self.rng = torch.Generator().manual_seed(seed)
        self.storage = self._fresh()
        self._mix()

    def _fresh(self):
        return torch.randperm(self.half, generator=self.rng) % 128

    def _mix(self):
        pool = torch.cat((self._fresh(), self.storage))
        shuffled = pool[torch.randperm(len(pool), generator=self.rng)]
        self.storage, train = shuffled.chunk(2)
        # DataLoader(shuffle=True) draws a worker seed, then RandomSampler draws
        # a separate seed for its permutation. Keep that CPU stream independent
        # of model initialization, as it was in the CUDA jobs.
        torch.empty((), dtype=torch.long).random_(generator=self.rng)
        seed = torch.empty((), dtype=torch.long).random_(generator=self.rng).item()
        order = torch.randperm(self.half, generator=torch.Generator().manual_seed(seed))
        self.batches = iter(train[order].view(-1, self.batch_size))

    def __iter__(self):
        return self

    def __next__(self):
        batch = next(self.batches, None)
        if batch is None:
            self._mix()
            batch = next(self.batches)
        return batch


def _lr(config, step):
    """One-based step, matching the scheduler advance *before* each Adam update."""
    peak = config["lr"]
    warmup = config["warmup_steps"]
    if step < warmup:
        return peak * ((step + 1) / warmup)
    if config["schedule"] == "constantwithwarmup":
        return peak
    # The scheduler uses floor division even though the trainer finishes the
    # final batch. This includes the small negative last Finetune update.
    end = config["tokens"] // config["batch_size"]
    if config["schedule"] == "linearwarmupdecay":
        return peak * ((end - step) / (end - warmup))
    progress = (step - warmup) / (end - warmup)
    floor = peak / 10  # used as a multiplier in the original LambdaLR
    return peak * (floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * progress)))


def _geometric_median(values, ids):
    """Weiszfeld iterations on the stored half, retaining float32 summation order."""
    points = values.cpu()
    rows = ids.numpy()

    def average(weights):
        # Repeated rows have identical weights but combining them before the
        # sum changes rounding. Accumulate in storage order in bounded chunks.
        weights = (weights / weights.sum()).numpy()
        result = np.zeros(points.shape[1], dtype=np.float32)
        for start in range(0, len(rows), 4096):
            take = slice(start, start + 4096)
            chunk = points.numpy()[rows[take]] * weights[take, None]
            chunk[0] += result
            np.add.accumulate(chunk, axis=0, out=chunk)
            result = chunk[-1].copy()
        return torch.from_numpy(result)

    def distances(center):
        return torch.stack([torch.linalg.norm(row - center) for row in points])[ids]

    center = average(torch.ones(len(ids), dtype=torch.float32))
    norms = distances(center)
    prev = norms.numpy().mean(dtype=np.float64)
    for _ in range(100):
        center = average(1 / norms.clamp_min(1e-6))
        norms = distances(center)
        objective = norms.numpy().mean(dtype=np.float64)
        if abs(prev - objective) <= 1e-20 * objective:
            break
        prev = objective
    return center.to(values.device)


def _initialize(x, y, base, cfg, storage):
    dim, width = cfg["dim"], cfg["width"]
    shapes = {"W_enc": (dim, width), "b_enc": (width,), "W_dec": (width, dim), "b_dec": (dim,)}
    if cfg["reconstruction"] == "target_l2_mean":
        shapes["b_dec_out"] = (dim,)
    if set(base) != set(shapes) or any(base[k].shape != shape for k, shape in shapes.items()):
        raise ValueError("Expected a fixed dictionary matching the paper architecture")
    if cfg["bias_init"] == "fixed_checkpoint":
        state = {k: base[k].detach().to(x, copy=True) for k in shapes}
    else:
        rng = torch.Generator(device=x.device).manual_seed(cfg["seed"])
        state = {key: x.new_zeros(shape) for key, shape in shapes.items()}
        for key in ("W_enc", "W_dec"):
            torch.nn.init.kaiming_uniform_(state[key], generator=rng)
        state["W_dec"].div_(state["W_dec"].norm(dim=1, keepdim=True))
        if cfg["bias_init"] == "mean":
            state["b_dec"] = x.cpu()[storage].mean(0).to(x.device)
            state["b_dec_out"] = y.cpu()[storage].mean(0).to(x.device)
        else:
            state["b_dec"] = _geometric_median(x, storage)
    return {k: v.requires_grad_() for k, v in state.items()}


def _loss(state, x, y, l1, inactive):
    pre = (x - state["b_dec"]) @ state["W_enc"] + state["b_enc"]
    decoder = state["W_dec"]
    if "b_dec_out" in state:
        code = pre.relu()
        error = (code @ decoder + state["b_dec_out"]) - y
        scaled = error.square() / y.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return scaled.mean(-1).mean() + l1 * code.abs().sum(1).mean()

    code = topk(pre, 32)
    residual = x - (code @ decoder + state["b_dec"])
    loss = _relative_error(residual, x)
    dead = inactive > 5000
    if dead.any():
        dead_pre = pre[:, dead]
        aux = topk(dead_pre, min(32, dead_pre.shape[1])) @ decoder[dead]
        loss = loss + _relative_error(aux - residual.detach(), residual.detach()) / 32
    # The mask above uses only previous batches, including for a feature that
    # fires again in this batch.
    inactive.add_(1).masked_fill_((code > 0).any(0), 0)
    return loss


@torch.inference_mode(False)
@torch.enable_grad()
def fit_paper(method, model, dataset, x, y, base):
    """Fit one 128-row subset and return detached, contiguous CPU tensors."""
    cfg = paper_config(method, model, dataset)
    if x.shape != (128, cfg["dim"]) or x.shape != y.shape or x.device != y.device:
        raise ValueError("Expected 128 matching activation pairs of the paper model dimension")
    x, y = x.detach().float(), y.detach().float()
    batches = ShuffleBuffer(cfg["batch_size"], cfg["buffer_batches"], cfg["seed"])
    state = _initialize(x, y, base, cfg, batches.storage)
    optimizer = torch.optim.Adam(state.values(), lr=cfg["lr"])
    decoder = state["W_dec"]
    tc = "b_dec_out" in state
    inactive = torch.zeros(cfg["width"], device=x.device, dtype=torch.long)
    for step in range(1, cfg["total_steps"] + 1):
        if tc:
            with torch.no_grad():
                decoder.div_(decoder.norm(dim=1, keepdim=True))
        lr = _lr(cfg, step)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        ids = next(batches).to(x.device)
        xb = x[ids]
        loss = _loss(state, xb, y[ids] if tc else xb, cfg["l1"], inactive)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite {method} loss at step {step}")
        loss.backward()
        if tc:
            with torch.no_grad():
                parallel = torch.einsum("ij,ij->i", decoder.grad, decoder)
                decoder.grad.sub_(parallel[:, None] * decoder)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == cfg["total_steps"]:
            print(f"{method} step={step} loss={loss.item():.6g} lr={lr:.4g}", flush=True)
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Non-finite trained dictionary")
    return {key: value.detach().cpu().contiguous() for key, value in state.items()}
