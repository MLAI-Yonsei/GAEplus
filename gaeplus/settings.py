"""Benchmark sizes and shared defaults for new runs."""

import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERAL = ("FineWeb", "Edgar", "HaluEval")
MEDICAL = ("MedQA", "MedRedQA", "MedQuAD")
METHODS = ("Fixed", "Finetune", "Retrain", "SAEBoost", "GAE", "GAE+")


@dataclass(frozen=True)
class Recipe:
    rank: int
    lam_pres: float
    lam_geom: float
    shrink: str
    bias: str
    eta: tuple[float, float]

    def __post_init__(self):
        if self.rank < 1 or not (self.lam_pres > 0 and self.lam_geom >= 0):
            raise ValueError("Invalid rank or regularization")
        if self.shrink not in ("decoder", "id") or self.bias not in ("fixed", "free"):
            raise ValueError("Unknown shrinkage reference or bias mode")
        if len(self.eta) != 2 or min(self.eta) < 0 or not 0 < sum(self.eta) <= 1:
            raise ValueError("Expected nonnegative weights with a sum in (0, 1]")


DEFAULT_RECIPE = Recipe(
    rank=32, lam_pres=0.2, lam_geom=0.1, shrink="decoder", bias="fixed", eta=(0.0, 1.0)
)
BOOST_DEFAULTS = {"steps": 100, "lr": 3e-4, "residual_width": 1024, "seed": 2026}


@dataclass(frozen=True)
class Setting:
    model: str
    dataset: str
    n_fit: int
    n_eval: int = 1000
    recipes: tuple[Recipe, ...] = (DEFAULT_RECIPE,) * 3

    @property
    def panel(self):
        return "medical" if self.dataset in MEDICAL else "general"

    @property
    def filename(self):
        return f"{self.model}_{self.dataset}.npz"


def settings(table):
    with (ROOT / f"configs/table{table}.csv").open() as stream:
        for row in csv.DictReader(stream):
            yield Setting(row["model"], row["dataset"], int(row["n_fit"]))
