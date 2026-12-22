"""Compute causal faithfulness from target logits in prompt order."""

import numpy as np

DELETIONS = (1, 2, 4, 8, 16, 32, 64, 128)
THRESHOLD = 0.1


def summarize(curves, fallback=None, *, allow_empty=False):
    """Return per-batch means and counts for [batch, prompt, 10] curves."""
    rows = np.asarray(curves, dtype=np.float64)
    if rows.ndim != 3 or rows.shape[-1] != 2 + len(DELETIONS) or not rows.size:
        raise ValueError("Expected [batches, prompts, 10] logits")
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite logits")
    replaced = np.zeros(rows.shape[:2], dtype=bool)
    if fallback is not None:
        fixed = np.asarray(fallback, dtype=np.float64)
        if fixed.shape != (1, *rows.shape[1:]) or not np.isfinite(fixed).all():
            raise ValueError("Expected one aligned Fixed curve per prompt")
        replaced = rows[..., 0] - rows[..., 1] <= THRESHOLD
        rows = np.where(replaced[..., None], fixed, rows)

    gap = rows[..., 0] - rows[..., 1]
    valid = gap > THRESHOLD
    count = valid.sum(axis=1)
    if not allow_empty and not count.all():
        raise ValueError("No valid prompts in a batch")
    # General benchmarks use all prompts if the entire batch fails the filter.
    selected = valid | (count[:, None] == 0)
    drop = (rows[..., :1] - rows[..., 2:]).mean(axis=-1)
    score = drop / np.maximum(np.abs(gap), 1e-8)
    aopc = np.clip(score, -1, 1).mean(axis=1, where=selected)
    comp = score.mean(axis=1, where=selected)
    return aopc, comp, count, replaced.sum(axis=1)
