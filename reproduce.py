"""Recompute Tables 2 and 3 from archived prompt-level deletion curves."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from gaeplus.metrics import summarize
from gaeplus.settings import GENERAL, MEDICAL, METHODS, ROOT, settings


def evaluate(setting, archive, methods):
    """Pool valid prompts within each batch, then weight batches equally."""
    for method in methods:
        curves = archive[method]
        expected = (1 if method == "Fixed" else 3, setting.n_eval, 10)
        if curves.shape != expected:
            raise ValueError(
                f"{setting.filename} {method}: expected {expected}, got {curves.shape}"
            )
        fallback = None
        if method == "GAE+":
            fallback = archive["fallback"] if "fallback" in archive else archive["Fixed"]
        aopc, comp, counts, replaced = summarize(
            curves, fallback, allow_empty=setting.panel == "general"
        )
        yield {
            "model": setting.model,
            "dataset": setting.dataset,
            "method": method,
            "nAOPC": float(aopc.mean()),
            "nComp": float(comp.mean()),
            "valid": "/".join(map(str, counts)),
            "fallback": "/".join(map(str, replaced)),
        }


def reproduce(table):
    methods = [m for m in METHODS if table == 2 or m != "Retrain"]
    for setting in settings(table):
        path = ROOT / "results" / f"table{table}" / setting.filename
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) - {"fallback"} != set(methods):
                raise ValueError(f"Unexpected method list in {path}")
            # Historical runs may contain fewer prompts than the current run target.
            fixed = archive["Fixed"]
            if fixed.ndim != 3 or not fixed.size:
                raise ValueError(f"{path} Fixed: expected nonempty [1, prompts, 10] curves")
            archived = replace(setting, n_eval=fixed.shape[1])
            yield from evaluate(archived, archive, methods)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def display(table, rows):
    precision = 3 if table == 2 else 4
    print(f"\nTable {table}    nAOPC / nComp")
    columns = (GENERAL, MEDICAL) if table == 2 else (("HaluEval", "MedQA"),)
    for group in columns:
        for model in sorted({r["model"] for r in rows}):
            print(f"\n{model:14}" + "".join(f"{d:>19}" for d in group))
            for method in METHODS:
                lookup = {
                    r["dataset"]: r for r in rows if r["model"] == model and r["method"] == method
                }
                if lookup:
                    pairs = [
                        f"{lookup[d]['nAOPC']:.{precision}f} / {lookup[d]['nComp']:.{precision}f}"
                        for d in group
                    ]
                    print(f"{method:14}" + "".join(f"{pair:>19}" for pair in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=int, choices=(2, 3))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    for table in [args.table] if args.table else [2, 3]:
        rows = list(reproduce(table))
        display(table, rows)
        write_csv(args.output / f"table{table}.csv", rows)


if __name__ == "__main__":
    main()
