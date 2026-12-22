# Prepare custom OOD inputs

Use [prepare_inputs.py](../prepare_inputs.py) to run a **new experiment** from local text. The table settings specify the adaptation sample count. For dataset-specific preparation, see [Table 2](paper_inputs.md) and [Table 3](llama_inputs.md). [Score replay](../README.md) needs no token banks.

## HaluEval example

From the repository root, install [requirements.txt](../requirements.txt). This example downloads [HaluEval QA](https://github.com/RUCAIBox/HaluEval/blob/main/data/qa_data.json), keeps the first occurrence of each question and reserves 1,000 questions for evaluation. The source file contains one JSON object per line.

```bash
mkdir -p assets/raw
curl -fL https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json \
  -o assets/raw/qa.jsonl
python - <<'PY'
import json
from pathlib import Path
raw = Path("assets/raw")
seen = set()
with (raw / "train.jsonl").open("w") as train, (raw / "eval.jsonl").open("w") as test:
    for line in (raw / "qa.jsonl").read_text().splitlines():
        question = json.loads(line)["question"].strip()
        if question and question not in seen:
            seen.add(question)
            print(line, file=test if len(seen) <= 1000 else train)
PY
python prepare_inputs.py gpt2_tc HaluEval --assets assets/gpt2_tc/HaluEval \
  --adaptation assets/raw/train.jsonl --evaluation assets/raw/eval.jsonl
```

After adding [model weights](../MODEL_RUNS.md), pass `--custom-inputs` to save the results under `outputs/model/custom/`.

```bash
python run_model.py gpt2_tc HaluEval --assets assets/gpt2_tc/HaluEval --custom-inputs
```

## Other datasets

Supply disjoint adaptation and evaluation files. The reader accepts UTF-8 `.txt` (one prompt per line), `.jsonl` (one string or object per line) and `.parquet`. Use a `text` field alone for preformatted prompts. Keep answers out of preformatted evaluation text. The reader skips blank or unusable rows and takes the first required records in file order. Check source licenses and record the revision and split you use.

| Dataset and example source | Fields and formatting |
| --- | --- |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | `text` |
| [Edgar](https://huggingface.co/datasets/jlohding/sp500-edgar-10k) | Risk factors in `item_1a`, with `item_1` as a fallback. This uses raw filing excerpts and omits the original GAE synthetic template. |
| [HaluEval](https://huggingface.co/datasets/pminervini/HaluEval) | `question` or `query` becomes `Question: …` followed by `Answer:`. A `dialogue` or `history` ends with `Assistant:`. |
| [MedQA](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) | `question`, optional `options` keyed by letter, `answer` |
| [MedQuAD](https://huggingface.co/datasets/prithvi1029/medquad-medical-qa) | `question`, `answer` |
| [MedRedQA](https://huggingface.co/datasets/bagga005/medredqa) | `title` and `body` form the question, `response` supplies the answer |

For example, download MedQA train and test files and build a Llama bank after placing the tokenizer in `backbone/`.

```bash
mkdir -p assets/raw
for split in train test; do
  curl -fL "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/main/phrases_no_exclude_${split}.jsonl" \
    -o "assets/raw/medqa_${split}.jsonl"
done
python prepare_inputs.py llama_sae MedQA --assets assets/llama_sae/MedQA \
  --adaptation assets/raw/medqa_train.jsonl --evaluation assets/raw/medqa_test.jsonl
```

GPT-2 and Pythia default to `gpt2` and `EleutherAI/pythia-1.4b` on the Hugging Face Hub. Use `--tokenizer PATH` for a matching local tokenizer. If you change the [shared recipe](../gaeplus/settings.py) to `shrink="id"` for Table 2, also pass `--reference FILE` with 2,000 in-distribution texts, e.g. [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) for GPT-2 or a [Pile subset](https://huggingface.co/datasets/monology/pile-uncopyrighted) for Pythia.

## How much data is needed?

- Evaluation uses the [shared default](../gaeplus/settings.py) of 1,000 prompts for both tables. Prompts include BOS and at most 255 more tokens, or 127 for Table 2 medical evaluation. Long questions retain the final answer cue. Documents and ID prompts retain their beginning.
- General and Llama adaptation use the first 384 and 48 usable prompts respectively. The loader shuffles these with seed 2026 to form three groups of 128 or 16. Structured QA prompts omit the answer.
- Table 2 medical adaptation includes available answers, appends EOS per record and packs the tokens as little-endian uint16. Supply at least 384 tokens. The loader samples 384 distinct token positions from the full stream and reconstructs the prefix ending at each position.

Choose a separate assets directory for each experiment. Existing token banks are protected from overwriting.
