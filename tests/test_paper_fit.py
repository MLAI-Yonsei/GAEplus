import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from gaeplus.paper_fit import (
    ShuffleBuffer,
    _geometric_median,
    _initialize,
    _loss,
    _lr,
    fit_paper,
    paper_config,
)


class PaperFit(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(43)
        self.x = torch.randn(128, 4, generator=rng)
        self.y = self.x.roll(1, dims=1)
        self.base = {
            "W_enc": torch.randn(4, 36, generator=rng),
            "W_dec": torch.randn(36, 4, generator=rng),
            "b_enc": torch.zeros(36),
            "b_dec": torch.zeros(4),
        }

    def test_budgets_and_scheduler_order(self):
        for model, steps, warmup in (("gpt2_tc", 19532, 976), ("pythia_sae", 1221, 61)):
            cfg = paper_config("Finetune", model, "Edgar")
            self.assertEqual(cfg["total_steps"], steps)
            self.assertEqual(cfg["warmup_steps"], warmup)
            self.assertAlmostEqual(_lr(cfg, 1) / cfg["lr"], 2 / warmup)
            self.assertEqual(_lr(cfg, warmup), cfg["lr"])
            self.assertEqual(_lr(cfg, steps - 1), 0)
            self.assertLess(_lr(cfg, steps), 0)
        tc = paper_config("Retrain", "pythia_tc", "MedQuAD")
        self.assertEqual(tc["buffer_batches"], 64)
        self.assertEqual(tc["total_steps"], 390625)
        self.assertEqual(_lr(tc, 390625), 2e-5)
        self.assertEqual(paper_config("Finetune", "pythia_tc", "Edgar")["buffer_batches"], 128)
        sae = paper_config("Retrain", "gpt2_sae", "MedQA")
        self.assertEqual(sae["total_steps"], 24415)
        self.assertAlmostEqual(_lr(sae, 24414), 9e-9, places=15)

    def test_buffer_matches_shuffled_dataloader_across_refills(self):
        # Compare the index-only sampler with the original three permutations.
        buffer = ShuffleBuffer(256, buffer_batches=2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            size = 4096
            rows = torch.arange(size) % 128
            storage = rows[torch.randperm(size)]
            for _ in range(3):
                mixed = torch.cat((rows[torch.randperm(size)], storage))
                storage, train = mixed[torch.randperm(2 * size)].chunk(2)
                for batch in DataLoader(train, batch_size=256, shuffle=True):
                    self.assertTrue(torch.equal(next(buffer), batch))
                    self.assertTrue(torch.equal(buffer.storage, storage))

    def test_retrain_initialization_uses_stored_half(self):
        cfg = paper_config("Retrain", "gpt2_tc", "FineWeb")
        cfg.update(width=36, dim=4)
        base = {**self.base, "b_dec_out": torch.zeros(4)}
        storage = torch.tensor([1, 2, 2, 2, 5])
        state = _initialize(self.x, self.y, base, cfg, storage)
        torch.testing.assert_close(state["b_dec"], self.x[storage].mean(0))
        torch.testing.assert_close(state["b_dec_out"], self.y[storage].mean(0))
        torch.testing.assert_close(state["W_dec"].norm(dim=1), torch.ones(36))
        torch.testing.assert_close(_geometric_median(self.x, storage), self.x[2], atol=3e-6, rtol=0)

    def test_transcoder_scales_coordinate_error_by_target_norm(self):
        state = {**self.base, "b_dec_out": torch.zeros(4)}
        code = (self.x @ state["W_enc"]).relu()
        error = code @ state["W_dec"] - self.y
        expected = (error.square().mean(1) / self.y.norm(dim=1)).mean()
        expected += 0.25 * code.sum(dim=1).mean()
        torch.testing.assert_close(_loss(state, self.x, self.y, 0.25, None), expected)

    def test_transcoder_first_update_matches_projected_adam(self):
        base = {**self.base, "b_dec_out": torch.zeros(4)}
        cfg = paper_config("Finetune", "gpt2_tc", "MedRedQA")
        # Magnify the update so an extra post-step normalization is detectable.
        cfg.update(dim=4, width=36, total_steps=1, lr=0.02, warmup_steps=4)
        state = {key: value.clone().requires_grad_() for key, value in base.items()}
        decoder = state["W_dec"]
        with torch.no_grad():
            decoder.div_(decoder.norm(dim=1, keepdim=True))
        optimizer = torch.optim.Adam(state.values(), lr=0.01)
        ids = next(ShuffleBuffer(256))
        x, y = self.x[ids], self.y[ids]
        code = ((x - state["b_dec"]) @ state["W_enc"] + state["b_enc"]).relu()
        error = code @ decoder + state["b_dec_out"] - y
        recon = (error.square() / y.norm(dim=1, keepdim=True)).mean(1).mean()
        (recon + 6e-5 * code.sum(dim=1).mean()).backward()
        with torch.no_grad():
            decoder.grad -= (decoder.grad * decoder).sum(dim=1, keepdim=True) * decoder
        optimizer.step()
        with patch("gaeplus.paper_fit.paper_config", return_value=cfg):
            actual = fit_paper("Finetune", "gpt2_tc", "MedRedQA", self.x, self.y, base)
        torch.testing.assert_close(actual, state)

    def test_sae_uses_previous_inactivity_and_no_l1(self):
        state = {key: torch.zeros_like(value) for key, value in self.base.items()}
        state["b_enc"][0] = 1
        state["W_dec"][0, 0] = 1
        x = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
        inactive = torch.full((36,), 5000)
        # The only active unit just fired again. Its auxiliary contribution
        # depends on the history before the current forward pass.
        self.assertEqual(_loss(state, x, x, 100, inactive).item(), 0.25)
        self.assertEqual(inactive[0], 0)
        self.assertEqual(inactive[1], 5001)
        self.assertEqual(_loss(state, x, x, 0, inactive).item(), 0.25 + 1 / 32)
        state["W_dec"][0, 0] = 0.5
        inactive.fill_(5001)
        self.assertAlmostEqual(_loss(state, x, x, 0, inactive).item(), 0.5625 + (1 / 2.25) / 32)

    def test_small_fits_are_deterministic_and_leave_fixed_untouched(self):
        for model in ("gpt2_tc", "gpt2_sae"):
            base = self.base.copy()
            if model.endswith("_tc"):
                base["b_dec_out"] = torch.zeros(4)
            before = {k: v.clone() for k, v in base.items()}
            for method in ("Finetune", "Retrain"):
                cfg = paper_config(method, model, "MedQA")
                cfg.update(dim=4, width=36, batch_size=16, buffer_batches=2, total_steps=2)
                y = self.y if model.endswith("_tc") else self.x
                with patch("gaeplus.paper_fit.paper_config", return_value=cfg):
                    a = fit_paper(method, model, "MedQA", self.x, y, base)
                    b = fit_paper(method, model, "MedQA", self.x, y, base)
                torch.testing.assert_close(a, b, atol=0, rtol=0)
                torch.testing.assert_close(base, before, atol=0, rtol=0)
                self.assertEqual(set(base), set(a))
                self.assertFalse(torch.equal(a["W_dec"], base["W_dec"]))
                self.assertTrue(all(v.is_contiguous() and not v.requires_grad for v in a.values()))

    def test_non_paper_inputs_rejected(self):
        with self.assertRaisesRegex(ValueError, "128"):
            fit_paper("Finetune", "gpt2_tc", "Edgar", self.x[:64], self.y[:64], self.base)
        with self.assertRaisesRegex(ValueError, "architecture"):
            x = torch.zeros(128, 768)
            fit_paper("Retrain", "gpt2_tc", "Edgar", x, x, self.base)
