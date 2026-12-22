"""Frozen input encoders and affine decoder parameters."""

import json

import torch


def topk(x, k):
    values, ids = x.topk(k, dim=-1)
    return torch.zeros_like(x).scatter(-1, ids, values.relu())


def load_dictionary(path, device, transcoder, residual=False):
    """Read the tensor-only state of a Table 2 dictionary."""
    from safetensors.torch import load_file

    state = load_file(str(path), device=str(device))
    w = state["W_dec"].T
    bias = state["b_dec_out" if transcoder else "b_dec"]

    def encode(x):
        pre = (x - state["b_dec"]) @ state["W_enc"] + state["b_enc"]
        if residual:
            return topk(pre, 5)
        return pre.relu() if transcoder else topk(pre, 32)

    return encode, (w, bias)


def load_scope(path, device):
    """Fold LlamaScope's activation normalization into both affine maps."""
    from safetensors.torch import load_file

    config = json.loads((path / "hyperparams.json").read_text())
    if (
        config["hook_point_in"] != "blocks.15.hook_resid_post"
        or (config.get("hook_point_out") or config["hook_point_in"]) != config["hook_point_in"]
        or (config.get("top_k") or config.get("k")) != 50
    ):
        raise ValueError("Expected LlamaScope L15R-32x, Top-K 50")
    state = load_file(str(path / "checkpoints/final.safetensors"), device=str(device))
    norms = config["dataset_average_activation_norm"]
    enc = state["encoder.weight"].float() * (64 / norms["in"])
    output_scale = (norms.get("out") or norms["in"]) / 64
    dec = state["decoder.weight"].float() * output_scale
    bias = state["decoder.bias"].float() * output_scale
    scope = Scope(enc.shape[1], enc.shape[0], device)
    scope.enc.load_state_dict({"weight": enc, "bias": state["encoder.bias"]})
    scope.dec.load_state_dict({"weight": dec, "bias": bias})
    scope.requires_grad_(False)
    return scope, (scope.dec.weight, scope.dec.bias)


class Scope(torch.nn.Module):
    """LlamaScope ranks features by activation times decoder norm."""

    def __init__(self, dim, width, device):
        super().__init__()
        self.enc = torch.nn.Linear(dim, width, device=device)
        self.dec = torch.nn.Linear(width, dim, device=device)

    def forward(self, x):
        scale = self.dec.weight.norm(dim=0).clamp_min(1e-8)
        return topk((self.enc(x) * scale).relu(), 50) / scale


def load_llama_control(path, device, method, dictionary):
    """Read an already normalized LlamaScope checkpoint from train.py."""
    from safetensors.torch import load_file

    state = load_file(str(path), device=str(device))
    width, dim = state["enc.weight"].shape
    # Bind the saved weights without allocating a second copy of the full SAE.
    net = Scope(dim, width, "meta")
    net.load_state_dict(state, assign=True)
    net.requires_grad_(False)
    if method == "Finetune":
        return net, (net.dec.weight, net.dec.bias)
    if method != "SAEBoost":
        raise ValueError(f"Unsupported LlamaScope method {method}")
    # Custom and older checkpoints use the original input and Top-5.
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        training = json.loads((f.metadata() or {}).get("training", "{}"))
    residual_input = training.get("residual_input", False)
    k = training.get("k", 5)
    if not 1 <= k <= width:
        raise ValueError("Invalid SAEBoost checkpoint sparsity")
    base, (w, b) = dictionary

    def encode(x):
        code = base(x)
        inputs = x - base.dec(code) if residual_input else x
        return torch.cat((code, topk(net.enc(inputs).relu(), k)), dim=-1)

    bias = b + net.dec.bias if residual_input else b
    return encode, (torch.cat((w, net.dec.weight), dim=1), bias)
