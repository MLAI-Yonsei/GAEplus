# Prepare Table 2 token banks

[prepare_paper_inputs.py](../prepare_paper_inputs.py) samples 1,000 evaluation prompts per dataset for new runs. [Score replay](../reproduce.py) uses the actual number of prompts in each set of archived curves. For Table 3, see [Llama inputs](llama_inputs.md). For a new dataset or split, see [custom inputs](inputs.md).

Install the [dependencies](../requirements.txt) and run from the repository root. For example, to prepare GPT-2 transcoder inputs from HaluEval, download only the QA file from the recorded revision.

```bash
mkdir -p data/HaluEval/qa
curl -fL https://huggingface.co/datasets/pminervini/HaluEval/resolve/12a856119f03975a94509091e8cada3e6be6ead7/qa/data-00000-of-00001.parquet \
  -o data/HaluEval/qa/data-00000-of-00001.parquet
python prepare_paper_inputs.py gpt2_tc HaluEval \
  --source data/HaluEval --assets assets/gpt2_tc/HaluEval
```

The default uses decoder shrinkage. If you change the [shared recipe](../gaeplus/settings.py) to `shrink="id"`, supply the ID reference shard too. For example, after obtaining the files below, run

```bash
python prepare_paper_inputs.py pythia_sae MedQuAD \
  --source data/MedQuAD --reference data/pile/train/00.jsonl.zst \
  --assets assets/pythia_sae/MedQuAD
```

The script loads the [pinned tokenizer](../gaeplus/paper_inputs.py) from the Hub or accepts a matching local directory with `--tokenizer PATH`. Use a separate assets directory per setting. Existing banks are protected from overwriting. Keep generated tokens private, particularly for medical records. Then continue with [training](paper_training.md) or [model evaluation](../MODEL_RUNS.md) using the same banks.

## Source files

Paths in the second column are relative to `--source`. Use the linked revisions and preserve source order. Obtain each dataset under its own access conditions. The repository does not redistribute source records.

| Dataset | Required files |
| --- | --- |
| [HaluEval](https://huggingface.co/datasets/pminervini/HaluEval/tree/12a856119f03975a94509091e8cada3e6be6ead7/qa) | `qa/data-00000-of-00001.parquet` |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc/data) | `data/CC-MAIN-2013-20/000_00000.parquet` for both backbones. Pythia also needs `data/CC-MAIN-2024-10/000_00000.parquet`. |
| [Edgar](https://huggingface.co/datasets/jlohding/sp500-edgar-10k/tree/93e3b9fdb866c3cc1455b7a4a298648661b34bc5/data) | `data/2010.parquet` through `data/2022.parquet` |
| [MedQA](https://huggingface.co/datasets/bigbio/med_qa/tree/484a6c066fe8e75c83edea0c88b5169316714fcd/med_qa_en_source) | Point to `med_qa_en_source` containing `{train,test}-00000-of-00001.parquet` with five choices per question. |
| [MedRedQA](https://data.csiro.au/dap/ws/v2/collections/62454/data) | Extract `medredqa.tar.gz` and point to the folder containing `medredqa_{train,test}.csv`. |
| [MedQuAD](https://github.com/abachaa/MedQuAD/tree/577bd37b96c02d1833b2c9eed2de9f96964e96cb) | Point to the repository root. The relative XML paths enter the record IDs. |

For ID shrinkage, `--reference` takes a single file. [Reference preprocessing](../gaeplus/reference_inputs.py) reads the first 2,000 documents containing at least 127 tokens and prepends BOS to the first 127 tokens of each document.

- GPT-2 uses [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext/tree/79d93d786212f7344586290adb811d4ae6a1762c/plain_text) `plain_text/train-00000-of-00080.parquet`.
- Pythia uses [Pile-uncopyrighted](https://huggingface.co/datasets/monology/pile-uncopyrighted/tree/3be90335b66f24456a5d6659d9c8d208c0357119/train) `train/00.jsonl.zst`.

## General datasets

The [sampler](../gaeplus/paper_inputs.py) uses seed 2026 and shuffles blocks of 2,048 HaluEval or FineWeb records and 128 Edgar filings. It collects 384 adaptation prompts and then 1,000 evaluation prompts, skipping duplicate sources and repeated token contexts. The [loader](../gaeplus/inputs.py) splits the adaptation bank into three groups of 128 using the same seed for every method.

- HaluEval renders the stripped question as `Question: {question}\nAnswer:`.
- FineWeb and plain Edgar take a period-delimited prefix of `text` or `item_1`. The formatter collects sentences until they reach 200 characters and caps the prompt at 500. Pythia FineWeb adaptation instead takes the first 256 tokens of the first 5,120 characters from the 2024 crawl.
- GPT-2 transcoder Edgar uses a synthetic risk and mitigation prompt for both adaptation and evaluation. Pythia uses it for adaptation. The generator reads filings by year and shuffles blocks of 128, preferring `item_1A` and falling back to `item_1` for missing values. Two random generators seeded with 2026 control segment order and clause choice. Each accepted context ends at the lead-in and contains exactly 256 tokens.

General prompts use at most 256 tokens. Pythia evaluation prompts start with BOS 0. The other general banks use content tokens alone.

## Medical datasets

MedQA and MedRedQA use the official training and test splits. MedQA concatenates the question, choices in source order and `Answer: {letter}. {answer}`. MedRedQA concatenates `{Title}\n\n{Body}\nAnswer: {Response}` and drops empty questions or responses. Evaluation excludes training questions and retains at most one record per question. The objective uses the recorded text for next-token prediction, including any answer text inside the window.

MedQuAD uses nonempty XML answers in sorted file order. Shared canonical URLs and normalized identical answers join records into connected components. Each group uses the hash of its smallest record ID. The integer SHA-256 of `2026|{group}` modulo 10,000 assigns values 0–6,999 to adaptation and 8,000–9,999 to evaluation. All records in a component stay together.

The [preprocessor](../gaeplus/paper_inputs.py) packs every adaptation document as BOS followed by its full content into `adaptation.tokens.bin` as little-endian uint16. The [loader](../gaeplus/inputs.py) adds a window BOS for each 127 stream tokens and reconstructs the prefix up to each selected position. The loader samples 384 distinct stream positions with seed 2026. Evaluation candidates need at least 63 content tokens. Sort by SHA-256 of `2026|{record_id}` and keep BOS plus up to 127 content tokens. The script writes 1,000 prompts to `evaluation.json`.

## Input checks

Preparation checks sample counts and token formats before writing the banks. Training reads only adaptation examples. To recompute the original scores from the saved curves, run `python reproduce.py`.
