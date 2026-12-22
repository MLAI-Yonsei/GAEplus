# Table 3 token banks

Place the [Llama backbone and LlamaScope weights](../MODEL_RUNS.md#table-3-weights) under the assets directory for each run. The tokenizer defaults to `backbone/tokenizer.json`. To prepare inputs separately, pass `--tokenizer /path/to/tokenizer.json` from the same Llama-3.1-8B checkpoint.

```bash
python prepare_paper_inputs.py llama_sae HaluEval \
    --source data/HaluEval --assets assets/llama_sae/HaluEval
python prepare_paper_inputs.py llama_sae MedQA \
    --source data/med_qa_en_source --assets assets/llama_sae/MedQA
```

The [Table 3 settings](../configs/table3.csv) use three fits of 16 prompts each. The script samples new inputs with seed 2026. Reusing the same source files and tokenizer makes this preparation repeatable. The sampled prompts and resulting scores can differ from the archived experiment.

- **HaluEval** uses `qa/data-00000-of-00001.parquet` from [the HaluEval QA download](paper_inputs.md). The [shared sampler](../gaeplus/paper_inputs.py) prepares 48 adaptation prompts and 1,000 evaluation prompts in the form `Question: …` followed by a new line and `Answer:`.
- **MedQA** uses the English source tables in [MedQA](https://huggingface.co/datasets/bigbio/med_qa). Supply `train-00000-of-00001.parquet` and `test-00000-of-00001.parquet` with the original list of options. The sampler draws 48 train rows and 1,000 test rows without replacement within each split. Each prompt includes the question, choices in source order and correct answer before truncation. The evaluation measures next-token interventions on this text.

[Preprocessing](../gaeplus/llama_inputs.py) prepends BOS 128000 and keeps up to 127 source tokens per prompt. Each file contains a flat list of token sequences. Training draws three groups of 16 without replacement from `adaptation.json`. Evaluation uses `evaluation.json`.

Continue with [the training settings](paper_training.md#table-3).
