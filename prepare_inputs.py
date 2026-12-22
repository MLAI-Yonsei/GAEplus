"""Build custom token banks in source order for one GAE+ model and dataset."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np

from gaeplus.inputs import uses_stream
from gaeplus.settings import MEDICAL, settings


def records(path):
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        with ParquetFile(path) as data:
            for batch in data.iter_batches(batch_size=128):
                yield from batch.to_pylist()
        return
    if path.suffix not in (".jsonl", ".txt"):
        raise ValueError(f"Expected .txt, .jsonl or .parquet: {path}")
    with path.open(encoding="utf-8") as data:
        for line in data:
            if line.strip():
                yield json.loads(line) if path.suffix == ".jsonl" else line.strip()


def format_record(row, dataset, *, include_answer=False):
    """Format a raw example, or accept an already formatted text field."""
    if isinstance(row, str):
        return row.strip()
    if not isinstance(row, dict):
        raise TypeError("Expected a string or a record with named fields")

    def field(*names):
        for name in names:
            value = row.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    if dataset == "Edgar":
        return field("item_1a", "item1a", "item_1A", "item1A", "risk_factors", "item_1", "text")
    if dataset == "HaluEval":
        dialogue = field("dialogue", "history", "conversation", "chat_history")
        if dialogue:
            return f"{dialogue}\nAssistant:"
        query = field("query", "question", "instruction", "prompt", "input")
        if query:
            return f"Question: {query}\nAnswer:"
    if dataset in MEDICAL:
        question = field("question", "Question")
        if dataset == "MedRedQA" and not question:
            question = "\n".join(filter(None, (field("title"), field("body"))))
        if question:
            parts = [f"Question: {question}"]
            options = row.get("options")
            if options:
                if not isinstance(options, dict):
                    raise ValueError("Expected options as a mapping from letters to choices")
                parts.extend(f"{key}. {value}" for key, value in sorted(options.items()))
            answer = field("answer", "Answer", "response") if include_answer else ""
            parts.append(f"Answer: {answer}".rstrip())
            return "\n".join(parts)
    return field("text")


def token_rows(path, dataset, tokenizer, *, stream=False):
    for row in records(path):
        text = format_record(row, dataset, include_answer=stream)
        if text:
            ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
            if ids:
                yield ids


def prompts(path, dataset, tokenizer, count, limit=256):
    rows = token_rows(path, dataset, tokenizer)
    result = []
    for ids in islice(rows, count):
        # Keep the prediction cue at the end of a long question.
        body = ids[: limit - 1] if dataset in ("Edgar", "FineWeb", "ID") else ids[1 - limit :]
        result.append([tokenizer.bos_token_id, *body])
    if len(result) != count:
        raise ValueError(f"{path}: need {count} prompts, found {len(result)}")
    return result


def medical_stream(rows, eos, required):
    """Pack the available source tokens for deterministic prefix sampling."""
    buf = bytearray()
    for ids in rows:
        tokens = [*ids, eos]
        if min(tokens) < 0 or max(tokens) > 65535:
            raise ValueError("Medical stream token IDs must fit uint16")
        buf.extend(np.asarray(tokens, dtype="<u2").tobytes())
    if len(buf) < required * 2:
        raise ValueError(f"Adaptation needs {required} tokens, found {len(buf) // 2}")
    return bytes(buf)


def prepare(setting, tokenizer, assets, adaptation, evaluation, reference=None):
    if adaptation.samefile(evaluation):
        raise ValueError("Supply separate adaptation and evaluation splits")
    need_id = any(r.shrink == "id" for r in setting.recipes)
    if need_id and reference is None:
        raise ValueError("This setting requires --reference for ID shrinkage")
    if tokenizer.bos_token_id is None:
        raise ValueError("A tokenizer with a BOS token is required")

    count = setting.n_fit * len(setting.recipes)
    stream = uses_stream(setting)
    name = "adaptation.tokens.bin" if stream else "adaptation.json"
    names = [name, "evaluation.json"]
    if need_id:
        names.append("reference.json")
    for filename in names:
        if (assets / filename).exists():
            raise FileExistsError(f"Choose a fresh assets directory, found {assets / filename}")

    dataset = setting.dataset
    data = {
        "evaluation.json": prompts(
            evaluation, dataset, tokenizer, setting.n_eval, 128 if stream else 256
        )
    }
    if need_id:
        data["reference.json"] = prompts(reference, "ID", tokenizer, 2000)
    if stream:
        expected_bos = 50256 if setting.model.startswith("gpt2") else 0
        if tokenizer.bos_token_id != expected_bos or tokenizer.eos_token_id is None:
            raise ValueError("Check tokenizer BOS/EOS against the model used for medical prefixes")
        rows = token_rows(adaptation, dataset, tokenizer, stream=True)
        data[name] = medical_stream(rows, tokenizer.eos_token_id, count)
    else:
        data[name] = prompts(adaptation, dataset, tokenizer, count)

    assets.mkdir(parents=True, exist_ok=True)
    for filename, value in data.items():
        with (assets / filename).open("xb") as output:
            output.write(
                value
                if isinstance(value, bytes)
                else json.dumps(value, separators=(",", ":")).encode()
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("dataset")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--adaptation", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="ID corpus for shrink=id")
    parser.add_argument(
        "--tokenizer", help="Override the default tokenizer with a local path or Hub ID"
    )
    args = parser.parse_args()
    table = 3 if args.model == "llama_sae" else 2
    setting = next(
        (s for s in settings(table) if (s.model, s.dataset) == (args.model, args.dataset)), None
    )
    if setting is None:
        parser.error("Unknown model/dataset pair. See configs/table2.csv and configs/table3.csv.")
    from transformers import AutoTokenizer

    defaults = {
        "gpt2": "gpt2",
        "pythia": "EleutherAI/pythia-1.4b",
        "llama": args.assets / "backbone",
    }
    source = args.tokenizer or defaults[args.model.split("_")[0]]
    tokenizer = AutoTokenizer.from_pretrained(source)
    try:
        prepare(setting, tokenizer, args.assets, args.adaptation, args.evaluation, args.reference)
    except (TypeError, ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Custom banks written to {args.assets}. Use run_model.py with --custom-inputs.")


if __name__ == "__main__":
    main()
