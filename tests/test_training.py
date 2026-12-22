import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from gaeplus.dictionaries import load_dictionary
from gaeplus.training import fit_dictionary


class Training(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(42)
        self.x = torch.randn(16, 8, generator=rng)

    def fit(self, method="Pretrain", transcoder=False, steps=1, l1=0.001, **kwargs):
        target = self.x.roll(1, dims=1) if transcoder else self.x
        batches = ((self.x, target) for _ in range(steps))
        return fit_dictionary(
            batches,
            method=method,
            transcoder=transcoder,
            width=64,
            seed=17,
            lr=0.01,
            l1=l1,
            total_steps=steps,
            **kwargs,
        )

    def test_pretrained_weights_round_trip_and_learn(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixed.safetensors"
            for transcoder in (False, True):
                errors = []
                for steps in (1, 40):
                    state = self.fit(transcoder=transcoder, steps=steps)
                    save_file(state, path)
                    encode, (w, b) = load_dictionary(path, "cpu", transcoder)
                    z = encode(self.x)
                    self.assertTrue((z >= 0).all())
                    if transcoder:
                        torch.testing.assert_close(w.norm(dim=0), torch.ones(64))
                    else:
                        self.assertLessEqual((z > 0).sum(1).max().item(), 32)
                    target = self.x.roll(1, dims=1) if transcoder else self.x
                    errors.append((target - (z @ w.T + b)).square().mean())
                self.assertLess(errors[1], errors[0])

    def test_l1_penalizes_transcoder_activations_only(self):
        def activation_sum(l1):
            state = self.fit(transcoder=True, steps=20, l1=l1)
            pre = (self.x - state["b_dec"]) @ state["W_enc"] + state["b_enc"]
            return pre.relu().sum().item()

        self.assertLess(activation_sum(1.0), activation_sum(0.0))
        torch.testing.assert_close(self.fit(l1=0), self.fit(l1=1.0))

    @torch.no_grad()
    def test_finetune_copies_weights_and_retrain_starts_fresh(self):
        for transcoder in (False, True):
            base = self.fit(transcoder=transcoder)
            base["b_enc"].add_(3)
            original = {key: value.clone() for key, value in base.items()}
            tuned = self.fit("Finetune", transcoder, base=base)
            self.assertFalse(torch.equal(tuned["b_enc"], base["b_enc"]))
            self.assertLess((tuned["b_enc"] - base["b_enc"]).abs().max().item(), 0.02)
            retrained = self.fit("Retrain", transcoder, base=base)
            torch.testing.assert_close(retrained, self.fit(transcoder=transcoder))
            torch.testing.assert_close(base, original)

    def test_invalid_training_inputs(self):
        with self.assertRaises(ValueError):
            self.fit("Finetune")
        with self.assertRaises(ValueError):
            self.fit("Finetune", True, base=self.fit())
        for batches in ([], [(self.x, self.x[:8])], [(self.x, self.x * float("nan"))]):
            with self.assertRaises(ValueError):
                fit_dictionary(
                    batches,
                    method="Pretrain",
                    transcoder=False,
                    width=32,
                    lr=0.01,
                    l1=0,
                    seed=0,
                )


class CorpusTraining(unittest.TestCase):
    """Exercise the corpus path without downloading a backbone."""

    class Tokenizer:
        bos_token_id = 99
        eos_token_id = 0

        def encode(self, text, **kwargs):
            return [int(i) for i in text.split()]

    def test_ood_windows_are_disjoint_and_exclude_bos(self):
        from argparse import Namespace
        from unittest.mock import Mock

        from train import corpus_batches

        model = Mock(tokenizer=self.Tokenizer())

        def cache(tokens, names_filter, **kwargs):
            x = tokens.float().unsqueeze(-1)
            return None, {names_filter[0]: x, names_filter[1]: x + 1}

        model.run_with_cache.side_effect = cache
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "records.jsonl"
            corpus.write_text('{"body":"1 2 3 4 5"}\n{"body":"6 7 8 9 10"}\n')
            args = Namespace(
                corpus=corpus,
                text_field="body",
                context=3,
                steps=2,
                method="Finetune",
                device="cpu",
                windows_per_step=1,
            )
            for i, expected in enumerate(([1, 2, 6, 7], [3, 4, 8, 9], [5, 0, 10, 0])):
                pairs = list(corpus_batches(model, 8, True, args, i))
                x, y = (torch.cat(parts).flatten() for parts in zip(*pairs))
                self.assertEqual(x.tolist(), expected)
                torch.testing.assert_close(y, x + 1)
            args.steps = 3
            with self.assertRaisesRegex(ValueError, "exhausted"):
                list(corpus_batches(model, 8, False, args, 0))

    def test_existing_checkpoint_is_protected(self):
        from argparse import Namespace

        from train import train

        with tempfile.TemporaryDirectory() as folder:
            fixed = Path(folder) / "fixed.safetensors"
            fixed.write_bytes(b"original")
            args = Namespace(assets=Path(folder), method="Pretrain", overwrite=False)
            with self.assertRaises(FileExistsError):
                train(args, None)
            self.assertEqual(fixed.read_bytes(), b"original")


class LlamaTraining(unittest.TestCase):
    def test_finetune_checkpoint_keeps_base_frozen(self):
        from gaeplus.dictionaries import Scope, load_llama_control
        from gaeplus.llama_training import fit_llama_control

        torch.manual_seed(17)
        base = Scope(8, 64, "cpu").requires_grad_(False)
        original = {key: t.clone() for key, t in base.state_dict().items()}
        x = torch.randn(16, 8)
        with torch.no_grad():
            state = fit_llama_control(
                base, x, "Finetune", steps=2, lr=3e-4, residual_width=16, seed=2026
            )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Finetune_s0.safetensors"
            save_file(state, path)
            model, (weight, bias) = load_llama_control(path, "cpu", "Finetune", None)
        torch.testing.assert_close(base.state_dict(), original)
        self.assertFalse(torch.equal(weight, base.dec.weight))
        self.assertFalse(any(t.requires_grad for t in model.parameters()))
        torch.testing.assert_close(model(x) @ weight.T + bias, model.dec(model(x)))
