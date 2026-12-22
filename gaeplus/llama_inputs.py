"""Prepare 16-shot Table 3 prompts using the Llama tokenizer."""

import random

from .paper_inputs import SEED, general_texts, medqa_text, parquet


def _medqa_texts(setting, source):
    rng = random.Random(SEED)
    result = {}
    for role, split, count in (
        ("adaptation", "train", 3 * setting.n_fit),
        ("evaluation", "test", setting.n_eval),
    ):
        path = source / f"{split}-00000-of-00001.parquet"
        rows = list(parquet(path))
        if len(rows) < count:
            raise ValueError(f"MedQA requires {count} {split} rows, found {len(rows)}")
        result[role] = [medqa_text(row) for row in rng.sample(rows, count)]
    return result


def llama_banks(setting, source, tokenizer):
    """Return flat, ordered adaptation and evaluation token lists."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    bos = tok.token_to_id("<|begin_of_text|>")
    if bos != 128000:
        raise ValueError("Expected Llama 3.1 tokenizer.json with BOS 128000")
    if setting.dataset == "HaluEval":
        texts = general_texts(setting, source)
    elif setting.dataset == "MedQA":
        texts = _medqa_texts(setting, source)
    else:
        raise ValueError(f"Unsupported Llama dataset: {setting.dataset}")

    def encode(text):
        return [bos, *tok.encode(text, add_special_tokens=False).ids[:127]]

    return {f"{role}.json": [encode(text) for text in rows] for role, rows in texts.items()}
