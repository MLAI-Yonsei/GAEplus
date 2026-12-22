# Training with benchmark presets

Use `train.py --paper` to fit the OOD baselines on local samples. SAEBoost uses seed 2026 for each fit. Its other defaults depend on the model and dataset. Fresh fits with these defaults can differ from the archived experiments.

Install [requirements.txt](../requirements.txt) and follow the input instructions for [Table 2](paper_inputs.md) or [Table 3](llama_inputs.md). Supply the matching [model weights](../MODEL_RUNS.md#table-2-weights) separately. The command records the training settings in each checkpoint.

## Table 2

Place `fixed.safetensors` in the same directory as the prepared token banks. Each method fits three dictionaries from the corresponding 128 activation pairs. To train a single method, replace `--method all` with, for example, `--method Finetune`.

```bash
dir=assets/gpt2_tc/HaluEval
python train.py gpt2_tc HaluEval --assets "$dir" --paper --method all
python run_model.py gpt2_tc HaluEval --assets "$dir" --batch-size 32 \
    --baselines Fixed Finetune Retrain SAEBoost GAE GAE+
```

[Finetune and Retrain](../gaeplus/paper_fit.py) reset the seed to 2026 per subset. The budget counts processed activation pairs, including repetitions of the same 128 rows. Training completes the final batch.

| Method | Dictionary | Adam learning rate | Batch | Steps | Warmup steps | Schedule after warmup |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Finetune | Transcoder | 2e-5 | 256 | 19,532 | 976 | Linear decay |
| Finetune | SAE | 3e-4 | 4,096 | 1,221 | 61 | Linear decay |
| Retrain | Transcoder | 2e-5 | 256 | 390,625 | 5,000 | Constant |
| Retrain | SAE | 3e-4 | 4,096 | 24,415 | 5,000 | Cosine |

[SAEBoost](../gaeplus/paper_boost.py) cycles the 128 activation pairs through a shuffle buffer to reach a budget of 100 million pairs per fit. It uses the same batch sizes, step counts and peak learning rates as Retrain above, with residual widths of 1,536 for GPT-2 and 2,048 for Pythia. AdamW warms up for the first 10% of steps and then decays the learning rate linearly. The residual dictionary has frozen zero decoder biases. It uses BatchTopK during training and Top-5 per example at inference.

## Table 3

Use a separate assets directory for each dataset. Regenerate any checkpoints made before the LlamaScope decoder bias normalization fix.

```bash
dir=assets/llama_sae/MedQA
python train.py llama_sae MedQA --assets "$dir" --paper --method all
python run_model.py llama_sae MedQA --assets "$dir" \
    --baselines Fixed Finetune SAEBoost GAE GAE+
```

[LlamaScope training](../gaeplus/llama_training.py) uses full-batch Adam on 16 inputs with seed 2026 per subset. Finetune uses LlamaScope's Top-50 encoder for 61 steps at learning rate 3e-4. SAEBoost trains for 5,000 steps at learning rate 3e-4 with residual width 512 on HaluEval and 1,024 on MedQA. It encodes the reconstruction residual, learns the residual decoder bias and uses BatchTopK (K = 2) during training and Top-2 at inference.

See [evaluation scope](../MODEL_RUNS.md#scores-and-settings). Use [custom training](training.md) with `--steps` to change the budget or work with new inputs. To recompute the archived scores without training, run `python reproduce.py`.
