"""Train dictionaries for run_model.py from text or adaptation inputs."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from gaeplus.inputs import load_adaptation
from gaeplus.llama_training import fit_llama_control, llama_params
from gaeplus.settings import CUSTOM_BOOST_DEFAULTS, settings
from gaeplus.training import fit_dictionary
from prepare_inputs import records
from run_model import TRAINED_BASELINES, load_lens, load_model


def documents(path, field):
    """Yield documents in source order from text, JSONL or Parquet."""
    for i, row in enumerate(records(path), 1):
        text = row.get(field) if isinstance(row, dict) else row
        if not isinstance(text, str):
            raise TypeError(f"Expected text in {path} record {i}, field {field}")
        yield text


def windows(texts, tokenizer, context):
    """Pack consecutive documents, reserving the first position for BOS."""
    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.eos_token_id
    if bos is None or tokenizer.eos_token_id is None:
        raise ValueError("Expected a tokenizer with an end-of-text token")
    pending = []
    for text in texts:
        pending.extend(tokenizer.encode(text, add_special_tokens=False, verbose=False))
        pending.append(tokenizer.eos_token_id)
        start = 0
        while start + context - 1 <= len(pending):
            yield [bos, *pending[start : start + context - 1]]
            start += context - 1
        pending = pending[start:]


@torch.no_grad()
def activations(model, layer, transcoder, tokens):
    prefix = f"blocks.{layer}."
    source, target = prefix + "ln2.hook_normalized", prefix + "hook_mlp_out"
    _, cache = model.run_with_cache(
        tokens, names_filter=[source, target], stop_at_layer=layer + 1, return_type=None
    )
    x = cache[source]
    return x, cache[target] if transcoder else x


def corpus_batches(model, layer, transcoder, args, subset):
    texts = documents(args.corpus, args.text_field)
    sequences = windows(texts, model.tokenizer, args.context)
    if args.method != "Pretrain":
        # Keep the three control fits on disjoint windows of the OOD corpus.
        sequences = islice(sequences, subset, None, 3)
    for step in range(args.steps):
        rows = list(islice(sequences, args.windows_per_step))
        if len(rows) != args.windows_per_step:
            raise ValueError(
                f"Corpus exhausted after {step} steps. Supply more text or reduce --steps."
            )
        tokens = torch.tensor(rows, device=args.device)
        x, y = activations(model, layer, transcoder, tokens)
        # Exclude the artificial BOS position from the training objective.
        yield x[:, 1:].flatten(0, 1), y[:, 1:].flatten(0, 1)


def subset_pair(model, layer, transcoder, sequences, device):
    """Select exactly the last-token pairs used by Table 2 adaptation."""
    pairs = []
    for sequence in sequences:
        tokens = torch.tensor([sequence], device=device)
        x, y = activations(model, layer, transcoder, tokens)
        pairs.append((x[:, -1].clone(), y[:, -1].clone()))
    return tuple(torch.cat(parts) for parts in zip(*pairs))


@torch.no_grad()
def train_llama(args, setting, jobs):
    """Extract the three small activation batches before allocating Adam state."""
    subsets = load_adaptation(setting, args.assets)
    (base, _), context = load_model(setting, args.assets, args.device)
    batches = [
        torch.cat([context(torch.tensor([seq], device=args.device))[0] for seq in subset])
        for subset in subsets
    ]
    # The context closure holds the backbone. Training only needs the frozen SAE.
    del context
    for i, method, path in jobs:
        params = (
            llama_params(method, setting.dataset)
            if args.paper
            else {
                "steps": args.steps,
                "lr": args.lr or llama_params(method, setting.dataset)["lr"],
                "residual_width": args.residual_width,
                "seed": args.seed,
            }
        )
        print(f"Training {path.name} with {params}", flush=True)
        state = fit_llama_control(base, batches[i], method, **params)
        metadata = dict(
            params,
            model=setting.model,
            dataset=setting.dataset,
            method=method,
            subset=i,
            paper=args.paper,
            custom_inputs=args.custom_inputs,
        )
        save_file(state, str(path), metadata={"training": json.dumps(metadata)})
        del state
        print(f"Saved {path}", flush=True)


def train_paper(setting, jobs, batches, base):
    """Reuse each set of 128 activation pairs across all requested methods."""
    from gaeplus.paper_boost import boost_params, fit_boost
    from gaeplus.paper_fit import fit_paper, paper_config

    key = (setting.model, setting.dataset)
    cfg = paper_config("Finetune", *key)
    dim, width = cfg["dim"], cfg["width"]
    shapes = {"W_dec": (width, dim), "W_enc": (dim, width), "b_dec": (dim,), "b_enc": (width,)}
    if setting.model.endswith("_tc"):
        shapes["b_dec_out"] = (dim,)
    if set(base) != set(shapes) or any(
        base[k].shape != shape or base[k].dtype != torch.float32 for k, shape in shapes.items()
    ):
        raise ValueError(f"Expected a float32 {setting.model} fixed dictionary with width {width}")
    for i, method, path in jobs:
        x, y = batches[i]
        if x.shape != (128, dim) or x.shape != y.shape:
            raise ValueError(f"Expected 128 activation pairs of dimension {dim}")
        boost = method == "SAEBoost"
        params = boost_params(setting.model) if boost else paper_config(method, *key)
        print(f"Training {path.name} with {params}", flush=True)
        if boost:
            state = fit_boost(setting.model, x, y, base)
        else:
            state = fit_paper(method, *key, x, y, base)
        metadata = dict(
            params,
            model=setting.model,
            dataset=setting.dataset,
            method=method,
            subset=i,
            paper=True,
        )
        save_file(state, str(path), metadata={"training": json.dumps(metadata)})
        del state
        print(f"Saved {path}", flush=True)


def train(args, setting):
    pretrain = args.method == "Pretrain"
    llama = not pretrain and setting.model == "llama_sae"
    methods = TRAINED_BASELINES[3 if llama else 2] if args.method == "all" else (args.method,)
    fixed = args.assets / "fixed.safetensors"
    jobs = (
        [(0, "Pretrain", fixed)]
        if pretrain
        else [
            (i, method, args.assets / f"{method}_s{i}.safetensors")
            for i in range(3)
            for method in methods
        ]
    )
    for _, _, path in jobs:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists. Choose a new directory or use --overwrite.")
    if llama:
        return train_llama(args, setting, jobs)
    subsets = None
    if not pretrain:
        if not fixed.is_file():
            raise FileNotFoundError(f"Train or supply {fixed} first.")
        if args.corpus is None:
            subsets = load_adaptation(setting, args.assets)
    elif not args.corpus.is_file():
        raise FileNotFoundError(args.corpus)
    model, layer, transcoder = load_lens(setting, args.device)
    base = None if pretrain else load_file(str(fixed), device=args.device)
    if args.paper:
        batches = [subset_pair(model, layer, transcoder, seqs, args.device) for seqs in subsets]
        del model
        return train_paper(setting, jobs, batches, base)
    gpt2 = setting.model.startswith("gpt2")
    width = (args.width or (24576 if gpt2 else 65536)) if pretrain else base["W_dec"].size(0)
    l1 = args.l1 if args.l1 is not None else (6e-5 if gpt2 else 2e-5)
    args.assets.mkdir(parents=True, exist_ok=True)
    for i, method, path in jobs:
        if subsets is not None:
            if method == methods[0]:
                pair = subset_pair(model, layer, transcoder, subsets[i], args.device)
            batches = (pair for _ in range(args.steps))
        else:
            batches = corpus_batches(model, layer, transcoder, args, i)
        residual = method == "SAEBoost"
        default_lr = CUSTOM_BOOST_DEFAULTS["lr"] if residual else (2e-5 if transcoder else 3e-4)
        params = {
            "method": method,
            "transcoder": transcoder,
            "width": args.residual_width if residual else width,
            "lr": args.lr or default_lr,
            "l1": l1 if transcoder and not residual else 0.0,
            "seed": args.seed + i,
            "total_steps": args.steps,
        }
        print(f"Training {path.name} with {params}", flush=True)
        state = fit_dictionary(batches, base=base, **params)
        metadata = dict(
            params,
            model=setting.model,
            dataset=setting.dataset,
            source="corpus" if args.corpus else f"subset_{i}",
            custom_inputs=args.custom_inputs,
            subset=i,
            context=args.context if args.corpus else None,
            windows_per_step=args.windows_per_step if args.corpus else None,
        )
        save_file(state, str(path), metadata={"training": json.dumps(metadata)})
        del state
        print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("dataset")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--method",
        choices=("Pretrain", *TRAINED_BASELINES[2], "all"),
        required=True,
        help="all trains the available OOD methods (LlamaScope supports Finetune and SAEBoost)",
    )
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--steps", type=int, help="Optimizer steps per custom fit")
    budget.add_argument(
        "--paper",
        action="store_true",
        help="Use the benchmark training presets for the selected model and dataset",
    )
    parser.add_argument("--corpus", type=Path, help="Text, JSONL or Parquet for ID or OOD training")
    parser.add_argument("--text-field", default="text", help="Text column for --corpus")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--windows-per-step", type=int, default=2)
    parser.add_argument("--width", type=int, help="Pretrain dictionary width")
    parser.add_argument("--residual-width", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--l1", type=float, help="ReLU transcoder sparsity coefficient")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--custom-inputs",
        action="store_true",
        help="Mark custom adaptation inputs in checkpoint metadata",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing checkpoints")
    args = parser.parse_args()
    table = 3 if args.model == "llama_sae" else 2
    setting = next(
        (s for s in settings(table) if (s.model, s.dataset) == (args.model, args.dataset)), None
    )
    if setting is None:
        parser.error(f"Choose a model and dataset from configs/table{table}.csv.")
    if args.paper:
        if args.method == "Pretrain" or args.corpus is not None or args.custom_inputs:
            parser.error(
                "--paper requires an OOD method and local benchmark banks. Omit --corpus and --custom-inputs."
            )
        if any(
            v is not None for v in (args.seed, args.lr, args.l1, args.width, args.residual_width)
        ):
            parser.error(
                "--paper fixes the seed, learning rate, L1 and widths. Use --steps to customize."
            )
    else:
        if args.seed is None:
            args.seed = 2026
        if args.residual_width is None:
            args.residual_width = CUSTOM_BOOST_DEFAULTS["residual_width"]
    if table == 3:
        if args.method not in (*TRAINED_BASELINES[3], "all"):
            parser.error("LlamaScope supports Finetune and SAEBoost only.")
        if args.corpus is not None or args.l1 is not None:
            parser.error("LlamaScope training uses adaptation subsets without --corpus or --l1.")
    if args.method == "Pretrain" and args.corpus is None:
        parser.error("Pretrain requires --corpus with ID text.")
    if args.method != "Pretrain" and args.width is not None:
        parser.error("Only Pretrain accepts --width. Controls use the fixed dictionary width.")
    if args.corpus and args.custom_inputs:
        parser.error("--custom-inputs only applies to adaptation banks. Omit it for --corpus.")
    if (args.steps is not None and args.steps < 1) or args.context < 2 or args.windows_per_step < 1:
        parser.error("Use positive steps and windows per step, and context >= 2.")
    min_width = max(setting.recipes[0].rank, 32 if args.model.endswith("_sae") else 1)
    if (args.residual_width is not None and args.residual_width < 5) or (
        args.width is not None and args.width < min_width
    ):
        parser.error(
            f"Use residual width >= 5 and dictionary width >= {min_width} for this setting."
        )
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Learning rate must be finite and positive.")
    if args.l1 is not None and (not math.isfinite(args.l1) or args.l1 < 0):
        parser.error("L1 must be finite and nonnegative.")
    if args.paper:
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
    train(args, setting)


if __name__ == "__main__":
    main()
