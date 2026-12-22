import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run_model
from gaeplus.settings import settings


class BaselineSelection(unittest.TestCase):
    def invoke(self, table, *names):
        setting = next(s for s in settings(table) if s.dataset == "HaluEval")
        setting = replace(setting, n_fit=1, n_eval=1)
        inputs = ([[[1]]] * 3, [[1]], None)
        dictionary = torch.relu, (torch.ones(1, 1), torch.zeros(1))

        def context(tokens):
            return tokens.float(), tokens.float(), lambda h: h[:, 0]

        with tempfile.TemporaryDirectory() as folder:
            argv = ["run_model.py", setting.model, setting.dataset, "--device", "cpu"]
            argv.extend(["--assets", folder, "--output", folder])
            if names:
                argv.extend(["--baselines", *names])
            with (
                patch("sys.argv", argv),
                patch.object(run_model, "settings", return_value=[setting]),
                patch.object(run_model, "load_inputs", return_value=inputs),
                patch.object(run_model, "load_model", return_value=(dictionary, context)),
                patch.object(run_model, "load_dictionary", return_value=dictionary),
                patch.object(run_model, "load_llama_control", return_value=dictionary),
                # Force a zero logit gap so GAE+ must use the Fixed curve.
                patch.object(run_model, "adapt", return_value=(torch.zeros(1, 1), torch.zeros(1))),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                run_model.main()
            path = Path(folder) / setting.filename
            with path.with_suffix(".csv").open() as stream, np.load(path) as archive:
                return list(csv.DictReader(stream)), dict(archive)

    def test_selection(self):
        default = ["Fixed", "GAE", "GAE+"]
        for table, names, expected in (
            (2, [], default),
            (2, default, default),
            (2, ["Finetune", "Retrain", "SAEBoost"], ["Finetune", "Retrain", "SAEBoost"]),
            (3, [], default),
            (3, ["ood_finetuned", "saeboost"], ["Finetune", "SAEBoost"]),
            (2, ["FiXeD", "fixed"], ["Fixed"]),
            (3, ["fixed", "gae"], ["Fixed", "GAE"]),
            (2, ["saeboost"], ["SAEBoost"]),
            (2, ["ood_retrained", "ood_finetuned"], ["Retrain", "Finetune"]),
        ):
            with self.subTest(table=table, names=names):
                rows, curves = self.invoke(table, *names)
                self.assertEqual([row["method"] for row in rows], expected)
                self.assertCountEqual(curves, expected)

    def test_gae_plus_alone_uses_fixed_without_reporting_it(self):
        rows, curves = self.invoke(2, "gae+")
        self.assertEqual([row["method"] for row in rows], ["GAE+"])
        self.assertEqual(rows[0]["fallback"], "1/1/1")
        self.assertEqual(float(rows[0]["nAOPC"]), 1.0)
        self.assertCountEqual(curves, ["GAE+", "fallback"])
        np.testing.assert_array_equal(curves["fallback"], [[[1.0] + [0.0] * 9]])

    def test_llama_training_excludes_retrain(self):
        import train

        argv = [
            "train.py",
            "llama_sae",
            "MedQA",
            "--assets",
            ".",
            "--steps",
            "1",
            "--method",
            "Retrain",
        ]
        with (
            patch("sys.argv", argv),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            train.main()
        self.assertEqual(error.exception.code, 2)

    def test_invalid_selection(self):
        for table, *names in (
            (2, "unknown"),
            (2, "all", "Fixed"),
            (2, "all"),
            (3, "ALL"),
            (3, "Retrain"),
            (3, "ood_retrained"),
        ):
            with self.subTest(table=table, names=names):
                with self.assertRaises(SystemExit) as error:
                    self.invoke(table, *names)
                self.assertEqual(error.exception.code, 2)
