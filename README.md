# GAE+

GAE+ adapts a sparse autoencoder or transcoder to a new distribution from a small batch of unlabeled activations. It keeps the encoder fixed, aligns the decoder with a shrinkage estimate of the target subspace, and refits the decoder by ridge regression.

## Reproduce

Use Python 3.11 or 3.12. The included per-prompt deletion curves let you recompute both tables on CPU.

```bash
git clone https://github.com/MLAI-Yonsei/GAEplus.git
cd GAEplus
python -m pip install numpy==1.26.4
python reproduce.py
```

For Table 2 alone, run `python reproduce.py --table 2`. The script prints nAOPC and nComp and writes full-precision scores, valid prompt counts and Fixed fallback counts to `outputs/`.

| Table | Explainers | Benchmarks | Inputs per fit |
| --- | --- | --- | ---: |
| [2a](configs/table2.csv) | GPT-2 Small and Pythia-1.4B, transcoder and Top-K SAE | FineWeb, Edgar, HaluEval | 128 |
| [2b](configs/table2.csv) | GPT-2 Small and Pythia-1.4B, transcoder and Top-K SAE | MedQA, MedRedQA, MedQuAD | 128 |
| [3](configs/table3.csv) | Llama-3.1-8B with LlamaScope L15R-32x | HaluEval, MedQA | 16 |

For example, the GPT-2 Small transcoder on HaluEval gives **0.905 / 0.996** with GAE+ and **0.735 / 0.737** with Fixed.

Run `python -m unittest discover -s tests -p test_tables.py` to check all 308 scores against the [paper values](results/reference.csv) using the [reporting conventions](MODEL_RUNS.md#scores-and-settings).

## Train and evaluate on new data

Use the [training walkthrough](docs/training.md) to pretrain a Top-32 SAE or ReLU transcoder for Table 2. You can also train Finetune and SAEBoost on both tables, and Retrain on Table 2. The [input preparation guide](docs/inputs.md) covers all six benchmarks and the Table 3 Llama settings.

| Command | Purpose |
| --- | --- |
| [prepare_inputs.py](prepare_inputs.py) | Tokenize separate adaptation and evaluation splits |
| [train.py](train.py) | Train and export dictionaries from ID text and OOD activations |
| [run_model.py](run_model.py) | Fit GAE and GAE+ and evaluate interventions on a backbone |

Use [`--baselines`](MODEL_RUNS.md#choose-baselines) with `run_model.py` to select methods. For example, `--baselines fixed gae` evaluates just those two methods and `--baselines Finetune SAEBoost` evaluates the two trained methods on either table.

New experiments require source data and model weights. The CPU replay above uses archived curves and runs without these inputs.

## Fit a decoder

Install the model dependencies with `python -m pip install -r requirements.txt`. Given a decoder `W` of shape `[d, k]`, its bias `b`, frozen codes `Z` of shape `[n, k]` and target activations `Y` of shape `[n, d]`, the [adaptation code](gaeplus/adaptation.py) runs directly on PyTorch tensors.

```python
from gaeplus.adaptation import adapt
from gaeplus.settings import Recipe

recipe = Recipe(rank=32, lam_pres=0.2, lam_geom=0.1,
                shrink="decoder", bias="fixed", eta=(0.0, 1.0))
W_plus, b_plus = adapt(W, b, Z, Y, recipe)
reconstruction = Z @ W_plus.T + b_plus
```

To generate fresh deletion curves from a backbone, explainer weights and tokenized inputs, see the [model evaluation guide](MODEL_RUNS.md).

## Acknowledgements

GAE+ builds on [Geometry-Adaptive Explainer](https://github.com/MLAI-Yonsei/GAE) by Lim et al. See the [Apache 2.0 license](LICENSE).
