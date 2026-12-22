"""Load local token banks and draw the same adaptation batches for every method."""

import json
import random

import numpy as np


def uses_stream(setting):
    return setting.model != "llama_sae" and setting.panel == "medical"


def check_prompts(rows, label, count=None):
    if not isinstance(rows, list) or (count is not None and len(rows) != count):
        raise ValueError(
            f"{label}: expected {count} prompts" if count else f"{label}: expected a list"
        )
    for row in rows:
        if not isinstance(row, list) or not row or any(type(i) is not int or i < 0 for i in row):
            raise ValueError(f"{label}: expected nonempty lists of nonnegative token IDs")


def medical_prefixes(stream, offsets, bos):
    """Each zero-based stream offset ends a prefix in a 127-token window."""
    result = []
    for offset in offsets:
        if not 0 <= offset < len(stream):
            raise ValueError("Invalid token position")
        start = offset - offset % 127
        result.append([bos, *stream[start : offset + 1].tolist()])
    return result


def adaptation_batches(setting, data):
    """Sample without replacement, independently of the optimizer RNG."""
    size = setting.n_fit
    count = len(setting.recipes) * size
    stream = uses_stream(setting)
    if stream:
        pool = np.frombuffer(data, dtype="<u2")
    else:
        # Older local Llama banks may use a sparse mapping of prompts.
        pool = list(data.values()) if isinstance(data, dict) else data
        check_prompts(pool, "Adaptation")
    if len(pool) < count:
        unit = "tokens" if stream else "prompts"
        raise ValueError(f"Adaptation needs {count} {unit}, found {len(pool)}")
    positions = random.Random(2026).sample(range(len(pool)), count)
    if stream:
        bos = 50256 if setting.model.startswith("gpt2") else 0
        prompts = medical_prefixes(pool, positions, bos)
    else:
        prompts = [pool[i] for i in positions]
    return [prompts[i : i + size] for i in range(0, count, size)]


def load_adaptation(setting, directory):
    """Load adaptation data without opening evaluation inputs."""
    if uses_stream(setting):
        data = (directory / "adaptation.tokens.bin").read_bytes()
    else:
        data = json.loads((directory / "adaptation.json").read_text())
    return adaptation_batches(setting, data)


def load_inputs(setting, directory, *, need_adaptation=True, need_reference=True):
    evaluation = json.loads((directory / "evaluation.json").read_text())
    check_prompts(evaluation, "Evaluation", setting.n_eval)
    batches = load_adaptation(setting, directory) if need_adaptation else None
    reference = None
    if need_reference and any(recipe.shrink == "id" for recipe in setting.recipes):
        reference = json.loads((directory / "reference.json").read_text())
        check_prompts(reference, "ID reference", 2000)
    return batches, evaluation, reference
