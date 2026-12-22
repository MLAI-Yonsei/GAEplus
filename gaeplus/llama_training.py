"""Full-batch LlamaScope adaptation on frozen residual-stream activations."""

import copy

import torch

from .dictionaries import Scope, topk


def llama_params(method, dataset=None):
    """Full-batch defaults for every Table 3 subset."""
    if method == "Finetune":
        return {"steps": 61, "lr": 3e-4, "seed": 2026}
    if method == "SAEBoost":
        widths = {"HaluEval": 512, "MedQA": 1024}
        if dataset not in widths:
            raise ValueError(f"Unsupported Table 3 dataset {dataset}")
        return {
            "steps": 5000,
            "lr": 3e-4,
            "seed": 2026,
            "residual_width": widths[dataset],
            "k": 2,
            "residual_input": True,
        }
    raise ValueError(f"Unsupported LlamaScope method {method}")


@torch.enable_grad()
def fit_llama_control(
    base, x, method, *, steps, lr, seed, residual_width=None, k=5, residual_input=False
):
    """Return a fine-tuned SAE or a separate residual dictionary in activation units."""
    torch.manual_seed(seed)
    if method == "Finetune":
        net = copy.deepcopy(base).requires_grad_(True)
        target = x
    elif method == "SAEBoost":
        if residual_width is None or not 1 <= k <= residual_width:
            raise ValueError("SAEBoost requires 1 <= k <= residual width")
        net = Scope(x.size(1), residual_width, x.device)
        # The Table 3 residual autoencoder learns its own decoder bias.
        if not residual_input:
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
            dense = net.enc(target if residual_input else x).relu().flatten()
            z = topk(dense, k * len(x)).view(len(x), -1)
        loss = (net.dec(z) - target).square().sum() / scale
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite {method} loss at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"{method} step={step + 1} loss={loss.item():.6g}", flush=True)
    return {key: value.cpu().contiguous() for key, value in net.state_dict().items()}
