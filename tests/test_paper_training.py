import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import train
from gaeplus.dictionaries import Scope, load_scope
from gaeplus.llama_training import llama_params


class PaperTraining(unittest.TestCase):
    def test_scope_affine_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "checkpoints").mkdir()
            state = {
                "encoder.weight": torch.randn(64, 8).bfloat16(),
                "encoder.bias": torch.randn(64).bfloat16(),
                "decoder.weight": torch.randn(8, 64).bfloat16(),
                "decoder.bias": torch.arange(1, 9).bfloat16(),
            }
            save_file(state, folder / "checkpoints/final.safetensors")
            for output in [10.8125, None]:
                config = {
                    "hook_point_in": "blocks.15.hook_resid_post",
                    "top_k": 50,
                    "dataset_average_activation_norm": {"in": 12, "out": output},
                }
                (folder / "hyperparams.json").write_text(json.dumps(config))
                net, (weight, bias) = load_scope(folder, "cpu")
                scale = (output or 12) / 64
                torch.testing.assert_close(weight, state["decoder.weight"].float() * scale)
                torch.testing.assert_close(bias, state["decoder.bias"].float() * scale)
                torch.testing.assert_close(
                    net.enc.weight, state["encoder.weight"].float() * (64 / 12)
                )
                torch.testing.assert_close(net.enc.bias, state["encoder.bias"].float())

    def test_shared_boost_defaults(self):
        from gaeplus.paper_boost import boost_params

        table2 = boost_params()
        table3 = llama_params("SAEBoost")
        self.assertEqual(table2["width"], table3["residual_width"])
        for key in ("steps", "lr", "seed"):
            self.assertEqual(table2[key], table3[key])

    def test_llama_budget_and_checkpoints(self):
        base = Scope(8, 64, "cpu").requires_grad_(False)
        boost = llama_params("SAEBoost")
        self.assertEqual(llama_params("Finetune"), {"steps": 61, "lr": 3e-4, "seed": 2026})
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "train.py",
                "llama_sae",
                "HaluEval",
                "--assets",
                tmp,
                "--paper",
                "--method",
                "all",
                "--device",
                "cpu",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(train, "load_adaptation", return_value=[[[1]] * 16] * 3) as load,
                patch.object(
                    train, "load_model", return_value=((base, None), lambda t: (torch.ones(1, 8),))
                ),
                redirect_stdout(io.StringIO()),
            ):
                train.main()
            load.assert_called_once()
            self.assertEqual(len(list(Path(tmp).glob("*.safetensors"))), 6)
            for method in ("Finetune", "SAEBoost"):
                with safe_open(Path(tmp) / f"{method}_s0.safetensors", framework="pt") as f:
                    meta = json.loads(f.metadata()["training"])
                    self.assertTrue(meta["paper"])
                    self.assertEqual(meta["steps"], llama_params(method)["steps"])
                    self.assertEqual(
                        f.get_tensor("enc.weight").shape[0],
                        64 if method == "Finetune" else boost["residual_width"],
                    )

    def test_paper_cli_rejects_mixed_budgets_and_unsupported_methods(self):
        for method, extra in [
            ("Retrain", []),
            ("Pretrain", []),
            ("Finetune", ["--steps", "2"]),
            ("SAEBoost", ["--lr", "1"]),
            ("Finetune", ["--custom-inputs"]),
        ]:
            argv = [
                "train.py",
                "llama_sae",
                "MedQA",
                "--assets",
                ".",
                "--paper",
                "--method",
                method,
                *extra,
            ]
            with (
                patch.object(sys, "argv", argv),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as err,
            ):
                train.main()
            self.assertEqual(err.exception.code, 2)

    def test_table2_checkpoint_metadata_and_separate_methods(self):
        from gaeplus.paper_boost import boost_params
        from gaeplus.paper_fit import paper_config
        from gaeplus.settings import settings

        # Exercise CLI dispatch and checkpoint export with reduced tensor sizes and budgets.
        setting = next(s for s in settings(2) if s.model == "gpt2_tc" and s.dataset == "Edgar")
        key = (setting.model, setting.dataset)
        base = {
            "W_enc": torch.randn(4, 32),
            "W_dec": torch.randn(32, 4),
            "b_enc": torch.zeros(32),
            "b_dec": torch.zeros(4),
            "b_dec_out": torch.zeros(4),
        }

        def tiny(method, model, dataset):
            return dict(
                paper_config(method, model, dataset),
                dim=4,
                width=32,
                total_steps=2,
                buffer_batches=2,
            )

        boost = dict(boost_params(), width=16, steps=2)
        with tempfile.TemporaryDirectory() as tmp:
            save_file(base, Path(tmp) / "fixed.safetensors")
            argv = [
                "train.py",
                *key,
                "--assets",
                tmp,
                "--paper",
                "--method",
                "all",
                "--device",
                "cpu",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(train, "load_adaptation", return_value=[[[1]] * 128] * 3) as load,
                patch.object(train, "load_lens", return_value=(None, 0, True)),
                patch.object(
                    train, "subset_pair", return_value=(torch.randn(128, 4), torch.randn(128, 4))
                ) as pair,
                patch("gaeplus.paper_fit.paper_config", tiny),
                patch("gaeplus.paper_boost.boost_params", return_value=boost),
                redirect_stdout(io.StringIO()),
            ):
                train.main()
            load.assert_called_once()
            self.assertEqual(pair.call_count, 3)
            for i in range(3):
                for method in ("Finetune", "Retrain", "SAEBoost"):
                    with safe_open(Path(tmp) / f"{method}_s{i}.safetensors", framework="pt") as f:
                        meta = json.loads(f.metadata()["training"])
                        self.assertTrue(meta["paper"])
                        self.assertEqual(
                            (meta["seed"], meta["subset"], meta["method"]), (2026, i, method)
                        )
                        self.assertEqual(
                            f.get_tensor("W_dec").size(0), 16 if method == "SAEBoost" else 32
                        )
