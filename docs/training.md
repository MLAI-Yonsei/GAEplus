# Train dictionaries

For Table 3, go to [Train LlamaScope baselines](#train-llamascope-baselines).

## Table 2 dictionaries

Use [train.py](../train.py) for GPT-2 Small and Pythia-1.4B. The backbone remains frozen. A Top-32 SAE reconstructs the normalized MLP input. A ReLU transcoder uses the same input to predict the MLP output. Both use the same layer and TransformerLens model as [run_model.py](../run_model.py).

These commands train new weights. The step counts below are examples for exercising the pipeline. The archived scores come from the supplied [deletion curves](../results/), and fresh runs can differ. For the original GAE training implementation and launchers, see [GAE at c6c1602](https://github.com/MLAI-Yonsei/GAE/tree/c6c1602201d76d17f8c0ee60366a35c7f41dcec3/scripts).

## Run a new experiment

From the repository root, install the dependencies and prepare separate training and evaluation files. For this GPT-2 transcoder example, use in-distribution (ID) text such as OpenWebText, at least 384 HaluEval adaptation prompts and 1,000 held-out evaluation prompts. See [input preparation](inputs.md) for formats and other settings. Use a clean assets directory for each experiment. If you already built the HaluEval banks in the input guide, skip the preparation command below.

```bash
python -m pip install -r requirements.txt
dir=assets/gpt2_tc/HaluEval
python prepare_inputs.py gpt2_tc HaluEval --assets "$dir" \
    --adaptation assets/raw/train.jsonl --evaluation assets/raw/eval.jsonl
python train.py gpt2_tc HaluEval --assets "$dir" \
    --method Pretrain --corpus assets/raw/openwebtext.jsonl --steps 1000
python train.py gpt2_tc HaluEval --assets "$dir" \
    --method all --steps 100 --custom-inputs
python run_model.py gpt2_tc HaluEval --assets "$dir" \
    --baselines Fixed Finetune Retrain SAEBoost GAE GAE+ --custom-inputs
```

The first training command writes `fixed.safetensors`. You can skip it if you supply a [compatible checkpoint](../MODEL_RUNS.md#table-2-weights). The second writes nine checkpoints, one per method and adaptation subset. The evaluator writes a CSV and an NPZ under `outputs/model/custom/`. For a Top-32 SAE, use `gpt2_sae` in every command and a separate directory. For Pythia, choose `pythia_sae` or `pythia_tc` and use ID text such as the Pile. Only the optional [ID shrinkage mode](inputs.md) requires an ID reference file.

## Choose a training budget

Use `--steps` for a custom budget or [`--paper`](paper_training.md) for the OOD presets. CUDA is the default. Use `--device cpu` for smaller training and evaluation runs. TransformerLens downloads the backbone on first use unless it is already cached.

- **ID pretraining** reads a local `.txt` file with one document per line, or a `.jsonl` or `.parquet` file with a string column named `text`. Use `--text-field` for another column. The tokenizer separates documents with EOS. Each optimizer step uses `--windows-per-step` windows (default 2) of `--context` tokens (default 128) including one excluded BOS per window. The example needs 254,000 source tokens including EOS. Training stops with an error if the corpus runs out.
- **OOD adaptation subsets** use the three batches sampled by the [input loader](../gaeplus/inputs.py) with seed 2026. Each step uses all 128 last-token activation pairs in one subset. Training never reads the evaluation file. Use `--custom-inputs` to mark local splits in the checkpoint metadata.
- **OOD corpus training** accepts `--corpus data/ood_train.txt` instead of the adaptation banks. Omit `--custom-inputs` on this training command. Windows 0, 3, 6, … go to s0, windows 1, 4, 7, … to s1 and the rest to s2. Supply three times the single-fit token budget. Keep this text separate from evaluation. This option changes the training budget and data relative to the 128-input experiment.

## Methods and defaults

| `--method` | Initialization and objective | Output |
| --- | --- | --- |
| `Pretrain` | Fresh dictionary, relative squared reconstruction error and an L1 penalty for the transcoder | `fixed.safetensors` |
| `Finetune` | Update a copy of the fixed dictionary on OOD activations | `Finetune_s{0,1,2}.safetensors` |
| `Retrain` | Start from fresh weights of the same width on OOD activations | `Retrain_s{0,1,2}.safetensors` |
| `SAEBoost` | Freeze the base, fit a BatchTopK residual dictionary to its reconstruction error and retain five residual features per input at inference | `SAEBoost_s{0,1,2}.safetensors` |

Use `--method all` for all three OOD controls, or run each method separately to vary its budget. The [optimizer code](../gaeplus/training.py) uses Adam with warmup for the base dictionaries and AdamW with zero weight decay for residuals. The residual sparsity budget decreases to five over the first 10% of steps. Residual biases are copied from the base and frozen.

- `--width` defaults to 24,576 for GPT-2 and 65,536 for Pythia. `--residual-width` defaults to 1,024.
- `--lr` defaults to 0.0003 for SAEBoost and SAE runs and 0.00002 for other transcoder runs. The transcoder `--l1` coefficient defaults to 0.00006 for GPT-2 and 0.00002 for Pythia. Residual training uses no L1 penalty.
- `--seed` defaults to 2026. With `--steps`, the subset index is added to the seed for each Table 2 control fit. Checkpoints include training settings in their safetensors metadata. Existing checkpoints are protected unless you specify `--overwrite`. Regenerate all controls if you replace the base.

## Train LlamaScope baselines

For HaluEval or MedQA, prepare the [backbone and LlamaScope weights](../MODEL_RUNS.md#table-3-weights) and [token banks](inputs.md) in the same assets directory. The training command reads only the adaptation inputs. The frozen Llama model supplies 16 last-token activations at layer 15 for each of three subsets. Training releases the backbone before fitting the dictionaries.

The following example uses custom banks. The step counts and residual width illustrate a new run. To recompute the archived Table 3 scores, use `python reproduce.py --table 3`.

```bash
dir=assets/llama_sae/HaluEval
python train.py llama_sae HaluEval --assets "$dir" --custom-inputs \
    --method Finetune --steps 61 --lr 0.0003
python train.py llama_sae HaluEval --assets "$dir" --custom-inputs \
    --method SAEBoost --steps 100 --residual-width 1024
python run_model.py llama_sae HaluEval --assets "$dir" --custom-inputs \
    --baselines Finetune SAEBoost
```

[Both methods](../gaeplus/llama_training.py) use full-batch Adam with a constant learning rate (default 0.0003) and reset the seed (default 2026) for each subset. Finetune updates a copy of LlamaScope using its Top-50 encoder. SAEBoost keeps LlamaScope frozen and learns to predict its reconstruction residual from the original activation. The residual decoder bias stays at zero. Training keeps up to 80 activations across the batch and inference keeps up to five per input.

Each method writes three safetensors files named by method and subset, such as `Finetune_s0.safetensors`. Keep the original `scope/` directory intact. The checkpoints already incorporate activation normalization. To train both methods with a shared budget, use `train.py` with `--method all`. Evaluation requires an explicit list of trained methods.
