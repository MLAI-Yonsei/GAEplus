import unittest
from unittest.mock import patch

import torch

from gaeplus.paper_boost import _batches, _loss, _schedule, boost_params, fit_boost


class PaperBoost(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(7)
        self.x = torch.randn((128, 8), generator=rng)
        self.base = {
            "W_enc": torch.randn(8, 40, generator=rng),
            "b_enc": torch.randn(40, generator=rng),
            "W_dec": torch.randn(40, 8, generator=rng),
            "b_dec": torch.randn(8, generator=rng),
        }

    def test_archived_training_budgets(self):
        for model, width in (("gpt2", 1536), ("pythia", 2048)):
            for kind, batch, steps, lr, processed in (
                ("tc", 256, 390625, 2e-5, 100000000),
                ("sae", 4096, 24415, 3e-4, 100003840),
            ):
                hp = boost_params(f"{model}_{kind}")
                self.assertEqual((hp["width"], hp["batch_size"], hp["lr"]), (width, batch, lr))
                self.assertEqual((hp["steps"], hp["horizon"]), (steps, steps))
                self.assertEqual((hp["tokens"], steps * batch), (100000000, processed))
                self.assertEqual((hp["sampling"], hp["buffer_batches"]), ("buffer", 128))
                self.assertEqual((hp["seed"], hp["k"]), (2026, 5))
                self.assertEqual((hp["schedule"], hp["warm"], hp["dense"]), ("linear", 0.1, 0.1))
                self.assertEqual(_schedule(hp, 0), (0, width))
                self.assertEqual(_schedule(hp, steps // 10), (lr, 5))
                self.assertEqual(_schedule(hp, steps), (0, 5))

    def test_schedule_uses_full_horizon(self):
        hp = dict(boost_params("gpt2_tc"), steps=100, horizon=100, width=25)
        self.assertEqual(_schedule(hp, 0), (0, 25))
        self.assertEqual(_schedule(hp, 5), (hp["lr"] * 0.5, 15))
        self.assertEqual(_schedule(hp, 10), (hp["lr"], 5))
        self.assertEqual(_schedule(hp, 55), (hp["lr"] * 0.5, 5))
        hp.update(schedule="constant", dense=0)
        self.assertEqual(_schedule(hp, 0), (hp["lr"], 5))

    def test_subset_permutations_and_full_batches(self):
        rng = torch.Generator().manual_seed(17)
        for size in (32, 128):
            hp = dict(boost_params("gpt2_sae"), sampling="subset", batch_size=size)
            batches = _batches(self.x, self.x, self.base, False, hp, rng)
            epochs = [
                torch.cat([next(batches)[0] for _ in range(128 // size)]) for _ in range(2)
            ]
            for epoch in epochs:
                torch.testing.assert_close(
                    epoch[:, 0].sort().values, self.x[:, 0].sort().values
                )
            if size == 128:
                torch.testing.assert_close(epochs[0], self.x)
            else:
                self.assertFalse(torch.equal(*epochs))

    def test_dead_feature_gradient_and_global_batch_topk(self):
        x = torch.tensor([[3.0, 2.0, -1.0], [1.0, 0.0, 0.0]])
        w = torch.eye(3, requires_grad=True)
        state = {"W_enc": torch.eye(3), "b_enc": torch.zeros(3), "W_dec": w}
        inactive = torch.full((3,), 9.0)
        loss = _loss(state, x, torch.zeros_like(x), 1, inactive)
        # Both retained activations come from row zero. The auxiliary error
        # backpropagates through the reconstruction when a feature dies.
        selected = torch.tensor([[3.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
        expected = (selected @ w).square().mean() * (1 + 1 / 32)
        torch.testing.assert_close(inactive, torch.tensor([0.0, 0.0, 10.0]))
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(
            torch.autograd.grad(loss, w), torch.autograd.grad(expected, w)
        )

    @torch.inference_mode()
    @patch("gaeplus.paper_boost.boost_params")
    def test_short_fit_is_repeatable_and_base_is_frozen(self, params):
        params.return_value = dict(
            boost_params("gpt2_sae"), steps=4, horizon=4, width=16, buffer_batches=2
        )
        before = {k: v.clone() for k, v in self.base.items()}
        args = ("gpt2_sae", self.x, self.x, self.base)
        result = fit_boost(*args)
        self.assertEqual(result["W_dec"].shape, (16, 8))
        self.assertEqual(result["b_dec"].count_nonzero(), 0)
        self.assertGreater(result["b_enc"].count_nonzero(), 0)
        torch.testing.assert_close(self.base, before)
        torch.testing.assert_close(result, fit_boost(*args), rtol=0, atol=0)

    def test_buffered_fit_consumes_base_initialization_draws(self):
        base = dict(self.base, b_dec_out=torch.ones(8))
        hp = dict(boost_params("gpt2_tc"), steps=1, horizon=10, width=16)
        with patch("gaeplus.paper_boost.boost_params", return_value=hp):
            state = fit_boost("gpt2_tc", self.x, self.x.roll(1, 1), base)
        # Warmup starts at LR zero, leaving the initial weights unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(hp["seed"])
            for shape in ((8, 40), (40, 8), (8, 16)):
                enc = torch.nn.init.kaiming_uniform_(torch.empty(shape))
        torch.testing.assert_close(state["W_enc"], enc, rtol=0, atol=0)
        torch.testing.assert_close(state["W_dec"].norm(dim=1), torch.ones(16))
        for name in ("b_dec", "b_dec_out"):
            self.assertEqual(state[name].count_nonzero(), 0)

    def test_reject_inconsistent_inputs(self):
        for y in (self.x[:64], self.x + 1):
            with self.assertRaises(ValueError):
                fit_boost("gpt2_sae", self.x, y, self.base)
