"""Fit and score one model/dataset setting with local inputs and weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gaeplus.adaptation import adapt
from gaeplus.dictionaries import load_dictionary, load_llama_control, load_scope
from gaeplus.inputs import load_inputs
from gaeplus.scoring import deletion_curve, lens_context, llama_context
from gaeplus.settings import ROOT, settings
from reproduce import evaluate, write_csv

DEFAULT_BASELINES = ("Fixed", "GAE", "GAE+")
TRAINED_BASELINES = {2: ("Finetune", "Retrain", "SAEBoost"), 3: ("Finetune", "SAEBoost")}


def select_baselines(names, table):
    """Resolve GAE's command-line names to the method labels used in output files."""
    available = DEFAULT_BASELINES + TRAINED_BASELINES[table]
    if names is None:
        return DEFAULT_BASELINES
    aliases = {name.lower(): name for name in available}
    aliases["ood_finetuned"] = "Finetune"
    if table == 2:
        aliases["ood_retrained"] = "Retrain"
    selected = []
    for name in names:
        method = aliases.get(name.lower())
        if method is None:
            raise ValueError(
                f"Unknown baseline {name!r} for Table {table}. Choose from {', '.join(available)}."
            )
        if method not in selected:
            selected.append(method)
    return tuple(selected)


def load_lens(setting, device):
    from transformer_lens import HookedTransformer

    spec = json.loads((ROOT / "configs/models.json").read_text())[setting.model]
    model = (
        HookedTransformer.from_pretrained(spec["name"], device=device, dtype=torch.float32)
        .eval()
        .requires_grad_(False)
    )
    transcoder = spec["kind"] == "transcoder"
    return model, spec["layer"], transcoder


def load_model(setting, path, device, *, need_fixed=True):
    if setting.model == "llama_sae":
        from transformers import AutoModelForCausalLM

        model = (
            AutoModelForCausalLM.from_pretrained(
                path / "backbone",
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to(device)
            .float()
            .eval()
            .requires_grad_(False)
        )
        dictionary = load_scope(path / "scope", device) if need_fixed else None
        return dictionary, lambda tokens: llama_context(model, tokens, 15)

    model, layer, transcoder = load_lens(setting, device)
    dictionary = (
        load_dictionary(path / "fixed.safetensors", device, transcoder) if need_fixed else None
    )
    return dictionary, lambda tokens: lens_context(model, tokens, layer, transcoder)


def control(folder, method, subset, device, transcoder, dictionary):
    """Score independently trained Table 2 controls, including Top-5 residuals."""
    path = folder / f"{method}_s{subset}.safetensors"
    if method != "SAEBoost":
        return load_dictionary(path, device, transcoder)
    base, (w, b) = dictionary
    residual, (wr, br) = load_dictionary(path, device, transcoder, residual=True)

    def encode(x):
        return torch.cat((base(x), residual(x)), dim=-1)

    return encode, (torch.cat((w, wr), dim=1), b + br)


@torch.no_grad()
def run(setting, assets, device, batch_size, baselines):
    needs_fit = "GAE" in baselines or "GAE+" in baselines
    batches, evaluation, reference = load_inputs(
        setting,
        assets,
        need_adaptation=needs_fit,
        need_reference="GAE+" in baselines,
    )
    need_fixed = needs_fit or "Fixed" in baselines or "SAEBoost" in baselines
    dictionary, context = load_model(setting, assets, device, need_fixed=need_fixed)
    if need_fixed:
        encode, (weight, bias) = dictionary
    profile = "llama" if setting.model == "llama_sae" else setting.panel

    def forward(seq):
        return context(torch.tensor([seq], device=device, dtype=torch.long))

    def score(encoder, decoder):
        rows = []
        for seq in evaluation:
            x, _, predict = forward(seq)
            rows.append(deletion_curve(encoder(x)[0], decoder, predict, batch_size))
        return np.asarray(rows)

    curves = {method: [] for method in baselines}
    if "Fixed" in curves or "GAE+" in curves:
        # Keep GAE+ reproducible even when Fixed is absent from the score table.
        key = "Fixed" if "Fixed" in curves else "fallback"
        curves[key] = [score(encode, (weight, bias))]
    id_targets = None
    if reference is not None:
        id_targets = torch.cat([forward(seq)[1].clone() for seq in reference])
    for i, recipe in enumerate(setting.recipes):
        if needs_fit:
            pairs = [forward(seq)[:2] for seq in batches[i]]
            x, y = (torch.cat(parts) for parts in zip(*pairs))
            codes = encode(x)
        for method in baselines:
            if method == "Fixed":
                continue
            print(f"Scoring {setting.model} {setting.dataset} s{i} {method}", flush=True)
            if method in ("GAE", "GAE+"):
                encoder = encode
                decoder = adapt(
                    weight,
                    bias,
                    codes,
                    y,
                    recipe,
                    method=method,
                    profile=profile,
                    id_targets=id_targets,
                )
            elif profile == "llama":
                path = assets / f"{method}_s{i}.safetensors"
                encoder, decoder = load_llama_control(path, device, method, dictionary)
            else:
                encoder, decoder = control(
                    assets, method, i, device, setting.model.endswith("_tc"), dictionary
                )
            curves[method].append(score(encoder, decoder))
            del encoder, decoder
    return {key: np.stack(values) for key, values in curves.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("dataset")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/model"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--baselines",
        nargs="+",
        metavar="METHOD",
        help=(
            "Choose one or more methods (default: Fixed GAE GAE+). "
            "Finetune and SAEBoost are available for both tables. Retrain is Table 2 only."
        ),
    )
    parser.add_argument(
        "--custom-inputs",
        action="store_true",
        help="Write this run to the custom output subdirectory",
    )
    args = parser.parse_args()
    table = 3 if args.model == "llama_sae" else 2
    matches = [s for s in settings(table) if (s.model, s.dataset) == (args.model, args.dataset)]
    if not matches or args.batch_size < 1:
        parser.error("Check model, dataset and batch size.")
    setting = matches[0]
    try:
        baselines = select_baselines(args.baselines, table)
    except ValueError as exc:
        parser.error(str(exc))
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    curves = run(
        setting,
        args.assets,
        args.device,
        args.batch_size,
        baselines,
    )
    output = args.output / "custom" if args.custom_inputs else args.output
    path = output / setting.filename
    rows = list(evaluate(setting, curves, baselines))
    write_csv(path.with_suffix(".csv"), rows)
    np.savez_compressed(path, **curves)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
