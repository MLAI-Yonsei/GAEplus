# Model evaluation

`run_model.py` fits the configured decoders, scores last-token interventions and saves new curves and scores under `outputs/model/`. It reads local token banks and explainer weights. The repository ships the numeric curves for [CPU replay](README.md#reproduce). Model weights and token banks are separate inputs.

```bash
python -m pip install -r requirements.txt
python run_model.py gpt2_tc HaluEval --assets assets/gpt2_tc/HaluEval
python run_model.py pythia_sae MedQA --assets assets/pythia_sae/MedQA --baselines fixed gae gae+ finetune retrain saeboost
python run_model.py llama_sae MedQA --assets assets/llama_sae/MedQA --baselines fixed gae+ Finetune SAEBoost
```

Choose a model and dataset from [Table 2](configs/table2.csv) or [Table 3](configs/table3.csv). Use `--batch-size` to set the number of interventions per forward pass. The original Table 2 prefix scorer used batches of 32.

## Choose baselines

Omit `--baselines` to evaluate Fixed, GAE and GAE+. To select specific methods, list them after the flag, separated by spaces. Names are case-insensitive. Both tables accept `ood_finetuned` for Finetune. Table 2 also accepts `ood_retrained` for Retrain.

| Option | Table 2 | Table 3 |
| --- | --- | --- |
| `--baselines finetune saeboost` | Finetune, SAEBoost | Finetune, SAEBoost |
| `--baselines retrain` | Retrain | Unsupported |
| `--baselines fixed gae` | Fixed, GAE | Fixed, GAE |
| `--baselines GAE+` | GAE+ | GAE+ |

The CSV includes only the selected methods. If you select GAE+ without Fixed, the runner saves the Fixed curves under `fallback` in the NPZ for score computation. Use a different `--output` directory to keep several runs for the same model and dataset.

## Local inputs

Use [benchmark preprocessing](docs/paper_inputs.md) or [your own splits](docs/inputs.md) to build local token banks. The loader uses seed 2026 to draw three disjoint sets of positions from the adaptation bank, 128 per set for Table 2 and 16 for Table 3. Use the same banks for training and evaluation. Regenerate trained checkpoints when switching banks. With `--custom-inputs`, evaluation writes to `outputs/model/custom/`.

Each run needs `evaluation.json`. Only GAE and GAE+ need adaptation inputs at evaluation time. Only GAE+ with ID shrinkage needs `reference.json`. JSON token banks contain lists of integer token sequences, including any start token. New samples can give different scores from the [archived curves](README.md#reproduce).

| File | Contents |
| --- | --- |
| `evaluation.json` | Ordered list of token sequences for every method |
| `adaptation.json` | General benchmarks and Llama use one list of token sequences |
| `adaptation.tokens.bin` | Table 2 medical datasets use a packed little-endian uint16 stream in place of `adaptation.json` |
| `reference.json` | For ID shrinkage, 2,000 token sequences from OpenWebText for GPT-2 or the Pile for Pythia |

For Table 2 medical batches, each sampled token ends a prefix in a window of 127 source tokens. The loader prepends BOS to the prefix.

## Table 2 weights

TransformerLens loads GPT-2 Small or Pythia-1.4B. [Model metadata](configs/models.json) specifies the backbone, layer and explainer type.

Use [train.py](docs/training.md) to train the fixed dictionary and controls, or export each explainer's float32 state dictionary to `fixed.safetensors` with these keys.

| Tensor | Shape | Use |
| --- | --- | --- |
| `W_enc`, `b_enc` | `[d, k]`, `[k]` | Encoder |
| `W_dec`, `b_dec` | `[k, d]`, `[d]` | Decoder matrix and input centering bias |
| `b_dec_out` | `[d]` | Transcoder output bias |

The SAE uses Top-32 and reconstructs the normalized MLP input. The ReLU transcoder predicts the MLP output. Both take their inputs from layer 8 for GPT-2 and layer 15 for Pythia.

For each selected training baseline, supply its three checkpoints. For example, `--baselines Finetune` loads `Finetune_s0.safetensors`, `Finetune_s1.safetensors` and `Finetune_s2.safetensors`. Retrain and SAEBoost use the same naming convention. Only Fixed, GAE, GAE+ and SAEBoost need `fixed.safetensors` at evaluation time. SAEBoost files hold the residual dictionary alone. The runner combines its top five features with the frozen base. Table 2 control weights are loaded after training.

## Table 3 weights

Place the Hugging Face [Llama-3.1-8B base model](https://huggingface.co/meta-llama/Llama-3.1-8B) in `backbone/` and the L15R-32x directory from [LlamaScope](https://huggingface.co/OpenMOSS-Team/Llama3_1-8B-Base-LXR-32x) in `scope/`. The loader reads `scope/hyperparams.json` and `scope/checkpoints/final.safetensors`. It folds activation normalization into the encoder and decoder. The intervention site is the layer 15 residual stream.

For Finetune and SAEBoost, [train the LlamaScope checkpoints](docs/training.md#train-llamascope-baselines) first. Finetune loads the complete adapted SAE for each subset. SAEBoost loads the residual dictionary for each subset and combines it with the frozen LlamaScope SAE. To evaluate all five Table 3 methods, use `--baselines Fixed Finetune SAEBoost GAE GAE+`.

Run `python reproduce.py --table 3` to recompute all five methods from the archived curves.

## Scores and settings

Both tables reuse previously evaluated prompts. The Table 2 comparisons do not provide an independent estimate of relative performance.

Each NPZ array has shape `[batches, prompts, 10]`. Fixed has one batch. Adapted methods have three. The first two entries are target logits for full and empty reconstructions. The remaining entries follow deletion of 1, 2, 4, 8, 16, 32, 64 and 128 features. The target is the original model's top next token. Single-feature effects rank the 64 largest activations.

For GAE+, replace a curve with its Fixed counterpart when the full-minus-empty margin is at most 0.1. The medical archives retain the Fixed curves from the adaptation scorer in `fallback` alongside the independently scored Fixed row. Apply the margin filter after replacement. Average valid prompts within each batch, then give each batch equal weight.

[Reference scores](results/reference.csv) contain the values printed in the paper, with three decimal places for Table 2 and four for Table 3. For GPT-2 transcoder Retrain on Edgar, the paper reports both scores as `0.000`. The replay retains the negative means.
