"""Prepare fresh benchmark inputs from local dataset files."""

import argparse
import json
from pathlib import Path

from gaeplus.inputs import adaptation_batches, check_prompts, uses_stream
from gaeplus.llama_inputs import llama_banks
from gaeplus.paper_inputs import REVISIONS, general_banks, medical_banks
from gaeplus.reference_inputs import reference_bank
from gaeplus.settings import settings


def table2_banks(setting, source, tokenizer, reference):
    needs_reference = any(recipe.shrink == "id" for recipe in setting.recipes)
    if needs_reference and reference is None:
        raise ValueError(
            "This setting uses ID shrinkage. Supply --reference as in docs/paper_inputs.md."
        )
    if setting.panel == "general":
        banks = general_banks(setting, source, tokenizer)
    else:
        banks = medical_banks(setting, source, tokenizer)
    if reference is not None:
        banks["reference.json"] = reference_bank(setting, reference, tokenizer)
    return banks


def write_banks(assets, banks):
    for name in banks:
        if (assets / name).exists():
            raise FileExistsError(f"Choose a fresh asset directory. Found {assets / name}")
    assets.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, data in banks.items():
        raw = data if isinstance(data, bytes) else json.dumps(data, separators=(",", ":")).encode()
        with (assets / name).open("xb") as out:
            out.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("dataset")
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Dataset root as in docs/paper_inputs.md",
    )
    parser.add_argument("--assets", type=Path, required=True, help="Destination for token banks")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="Local tokenizer directory, or tokenizer.json for Llama",
    )
    parser.add_argument("--reference", type=Path, help="OpenWebText or Pile shard for ID shrinkage")
    args = parser.parse_args()
    table = 3 if args.model == "llama_sae" else 2
    setting = next(
        (s for s in settings(table) if (s.model, s.dataset) == (args.model, args.dataset)),
        None,
    )
    if setting is None:
        parser.error("Unknown setting. See configs/table2.csv and configs/table3.csv.")
    try:
        if table == 3:
            if args.reference is not None:
                parser.error("Table 3 has no ID reference bank")
            path = args.tokenizer or args.assets / "backbone/tokenizer.json"
            banks = llama_banks(setting, args.source, path)
        else:
            from transformers import AutoTokenizer

            name, revision = REVISIONS[args.model.split("_")[0]]
            tokenizer = (
                AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
                if args.tokenizer
                else AutoTokenizer.from_pretrained(name, revision=revision)
            )
            banks = table2_banks(setting, args.source, tokenizer, args.reference)
        name = "adaptation.tokens.bin" if uses_stream(setting) else "adaptation.json"
        adaptation_batches(setting, banks[name])
        check_prompts(banks["evaluation.json"], "Evaluation", setting.n_eval)
        write_banks(args.assets, banks)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Prepared {args.model} {args.dataset} banks written to {args.assets}")


if __name__ == "__main__":
    main()
