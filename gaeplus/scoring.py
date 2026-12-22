"""Last-token causal deletion curves for transcoders and sparse autoencoders."""

import torch

from .metrics import DELETIONS


def deletion_curve(code, decoder, predict, batch_size=32):
    """Rank 64 candidates by single-feature effects, then delete nested sets."""
    w, b = decoder

    def score(features):
        hidden = features @ w.T + b
        hidden[~features.any(dim=1)] = 0
        return torch.cat([predict(chunk) for chunk in hidden.split(batch_size)]).float()

    full = score(code[None])[0]
    empty = score(torch.zeros_like(code)[None])[0]
    order = torch.argsort(code, descending=True)
    candidates = order[:64]
    ablated = code.expand(len(candidates), -1).clone()
    ablated[torch.arange(len(candidates), device=code.device), candidates] = 0
    effects = full - score(ablated)
    active = code[candidates] != 0
    effects[~active] = 0
    # Re-evaluate near ties individually to reduce batch-dependent rank changes.
    gaps = (effects[:, None] - effects[None, :]).abs().fill_diagonal_(torch.inf)
    bound = 2e-4 * (1 + torch.maximum(full.abs(), (full - effects).abs().max()))
    for i in (active & (gaps.amin(1) <= bound)).nonzero().flatten().tolist():
        effects[i] = full - score(ablated[i : i + 1])[0]
    order = torch.cat([candidates[effects.argsort(descending=True)], order[64:]])
    deleted = code.expand(len(DELETIONS), -1).clone()
    for row, count in zip(deleted, DELETIONS):
        row[order[:count]] = 0
    return torch.cat([full[None], empty[None], score(deleted)]).tolist()


def lens_context(model, tokens, layer, transcoder):
    """Reuse the original prefix and recompute the suffix after the intervention."""
    prefix = f"blocks.{layer}."
    parallel = model.cfg.parallel_attn_mlp
    sites = ["ln2.hook_normalized", "hook_mlp_out", "hook_resid_post"]
    sites += ["hook_resid_pre", "hook_attn_out"] if parallel else ["hook_resid_mid"]
    logits, cache = model.run_with_cache(tokens, names_filter=[prefix + s for s in sites])
    target = int(logits[0, -1].argmax())
    normalized = cache[prefix + "ln2.hook_normalized"]
    x = normalized[:, -1]
    y = cache[prefix + "hook_mlp_out"][:, -1] if transcoder else x
    if parallel:
        branch = cache[prefix + "hook_resid_pre"] + cache[prefix + "hook_attn_out"]
    else:
        branch = cache[prefix + "hook_resid_mid"]

    def predict(hidden):
        if transcoder:
            mlp = hidden
        else:
            inputs = normalized.expand(len(hidden), -1, -1).clone()
            inputs[:, -1] = hidden
            mlp = model.blocks[layer].apply_mlp(inputs)[:, -1]
        resid = cache[prefix + "hook_resid_post"].expand(len(hidden), -1, -1).clone()
        resid[:, -1] = branch[:, -1] + mlp
        if len(hidden) == 1:
            return model(resid, start_at_layer=layer + 1)[:, -1, target]
        last = f"blocks.{model.cfg.n_layers - 1}.hook_resid_post"
        _, suffix = model.run_with_cache(
            resid, start_at_layer=layer + 1, names_filter=[last], return_type=None
        )
        return model.ln_final(suffix[last][:, -1]) @ model.W_U[:, target] + model.b_U[target]

    return x, y, predict


def llama_context(model, tokens, layer):
    """Intervene on the residual stream after the selected Llama block."""
    result = model(tokens, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    target = int(result.logits[0, -1].argmax())
    x = result.hidden_states[layer + 1][:, -1].clone()

    def predict(hidden):
        def replace(module, args, output):
            changed = (output[0] if isinstance(output, tuple) else output).clone()
            changed[:, -1] = hidden
            return (changed, *output[1:]) if isinstance(output, tuple) else changed

        handle = model.model.layers[layer].register_forward_hook(replace)
        try:
            out = model(tokens.expand(len(hidden), -1), use_cache=False, logits_to_keep=1)
            return out.logits[:, -1, target]
        finally:
            handle.remove()

    return x, x, predict
