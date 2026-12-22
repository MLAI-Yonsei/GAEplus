"""Full-batch LlamaScope adaptation on frozen residual-stream activations."""

import copy

import torch

from .dictionaries import Scope, topk
from .settings import BOOST_DEFAULTS


def llama_params(method):
    """Full-batch defaults for every Table 3 subset."""
    if method == "Finetune":
        return {"steps": 61, "lr": 3e-4, "seed": 2026}
    if method == "SAEBoost":
        return BOOST_DEFAULTS.copy()
    raise ValueError(f"Unsupported LlamaScope method {method}")


@torch.enable_grad()
def fit_llama_control(base, x, method, *, steps, lr, seed, residual_width=None):
    """Return a fine-tuned SAE or a separate residual dictionary in activation units."""
    torch.manual_seed(seed)
    if method == "Finetune":
        net = copy.deepcopy(base).requires_grad_(True)
        target = x
    elif method == "SAEBoost":
        if residual_width is None or residual_width < 5:
            raise ValueError("SAEBoost needs at least five residual features")
        net = Scope(x.size(1), residual_width, x.device)
        net.dec.bias.requires_grad_(False).zero_()
        with torch.no_grad():
            target = x - base.dec(base(x))
    else:
        raise ValueError(f"Unsupported LlamaScope method {method}")

    optimizer = torch.optim.Adam(net.parameters(), lr=lr, foreach=False)
    scale = target.square().sum().clamp_min(1e-8)
    for step in range(steps):
        if method == "Finetune":
            z = net(x)
        else:
            # Encode the original activation and fit its reconstruction residual.
            dense = net.enc(x).relu().flatten()
            z = topk(dense, 5 * len(x)).view(len(x), -1)
        loss = (net.dec(z) - target).square().sum() / scale
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite {method} loss at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"{method} step={step + 1} loss={loss.item():.6g}", flush=True)
    return {key: value.cpu().contiguous() for key, value in net.state_dict().items()}
