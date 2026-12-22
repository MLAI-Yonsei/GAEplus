import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gaeplus.inputs import medical_prefixes
from gaeplus.metrics import summarize
from gaeplus.settings import DEFAULT_RECIPE, METHODS, ROOT, settings
from reproduce import evaluate, reproduce


class Tables(unittest.TestCase):
    def test_all_reference_scores(self):
        with (ROOT / "results/reference.csv").open() as stream:
            key_fields = ("model", "dataset", "method")
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, [*key_fields, "paper_nAOPC", "paper_nComp"])
            expected = {tuple(row[f] for f in key_fields): row for row in reader}
        self.assertEqual(len(expected), 154)
        for table, size in [(2, 144), (3, 10)]:
            precision = 3 if table == 2 else 4
            actual = list(reproduce(table))
            self.assertEqual(len(actual), size)
            for row in actual:
                key = tuple(row[f] for f in key_fields)
                reference = expected.pop(key)
                for metric in ("nAOPC", "nComp"):
                    printed = reference[f"paper_{metric}"]
                    if key == ("gpt2_tc", "Edgar", "Retrain"):
                        # The paper prints both negative means as zero for this row.
                        self.assertLess(row[metric], 0, msg=f"{key} {metric}")
                        self.assertEqual(printed, "0.000")
                    else:
                        self.assertEqual(
                            f"{row[metric]:.{precision}f}", printed, msg=f"{key} {metric}"
                        )
        self.assertFalse(expected)

    def test_experiment_sizes(self):
        for table, count, n_fit in ((2, 24, 128), (3, 2, 16)):
            with (ROOT / f"configs/table{table}.csv").open() as stream:
                self.assertEqual(next(csv.reader(stream)), ["model", "dataset", "n_fit"])
            runs = list(settings(table))
            self.assertEqual(len(runs), count)
            for run in runs:
                self.assertEqual(run.recipes, (DEFAULT_RECIPE,) * 3)
                self.assertEqual(run.n_fit, n_fit)
                self.assertEqual(run.n_eval, 1000)

    def test_archive_prompt_counts(self):
        setting = next(settings(2))
        fixed = np.zeros((1, 2, 10))
        fixed[..., 0] = 1
        curves = {name: np.zeros((3, 2, 10)) for name in METHODS}
        curves["Fixed"] = fixed
        curves["fallback"] = fixed

        # New model runs must still match the requested evaluation size.
        for methods in (METHODS, ("GAE",), ("GAE+",)):
            selected = {name: curves[name] for name in (*methods, "fallback")}
            with self.subTest(methods=methods), self.assertRaises(ValueError):
                list(evaluate(setting, selected, methods))

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("reproduce.ROOT", Path(directory)),
            patch("reproduce.settings", return_value=[setting]),
        ):
            path = Path(directory) / "results/table2" / setting.filename
            path.parent.mkdir(parents=True)
            np.savez(path, **curves)
            rows = {row["method"]: row for row in reproduce(2)}
            self.assertEqual(rows["Fixed"]["valid"], "2")
            self.assertEqual(rows["GAE+"]["valid"], "2/2/2")
            self.assertEqual(rows["GAE+"]["fallback"], "2/2/2")

            for name, shape in (
                ("Fixed", (2, 10)),
                ("Fixed", (1, 0, 10)),
                ("Fixed", (2, 2, 10)),
                ("Fixed", (1, 2, 9)),
                ("GAE", (3, 1, 10)),
                ("fallback", (1, 1, 10)),
            ):
                with self.subTest(name=name, shape=shape):
                    np.savez(path, **{**curves, name: np.zeros(shape)})
                    with self.assertRaises(ValueError):
                        list(reproduce(2))

    def test_medical_windows(self):
        stream = np.arange(254)
        self.assertEqual(medical_prefixes(stream, [0, 128], 99), [[99, 0], [99, 127, 128]])

    def test_fallback_before_filter_and_clip_before_mean(self):
        def curve(full, deleted):
            return [full, 0] + [deleted] * 8

        native = [[curve(0.1, 0), curve(2, 3), curve(0, 1)]]
        fixed = [[curve(1, -2), curve(1, 0), curve(0, 0)]]
        aopc, comp, count, replaced = summarize(native, fixed)
        np.testing.assert_allclose([aopc, comp, count, replaced], [[0.25], [1.25], [2], [2]])
        with self.assertRaises(ValueError):
            summarize(native, np.zeros((1, 2, 10)))
        with self.assertRaises(ValueError):
            summarize([[[np.nan] * 10]])
