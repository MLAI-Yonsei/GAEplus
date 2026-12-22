import unittest
from dataclasses import replace

import torch

from gaeplus.adaptation import adapt, align, refit
from gaeplus.scoring import deletion_curve
from gaeplus.settings import Recipe


class Adaptation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.w, self.b = torch.randn(8, 16), torch.randn(8)
        self.z, self.y = torch.rand(5, 16), torch.randn(5, 8)
        self.recipe = Recipe(6, 0.2, 0.1, "decoder", "fixed", (0.125, 0.5))

    def test_mixture_and_fixed_bias_above_sample_rank(self):
        first, basis = align(self.w, self.y, 6, True, None, False)
        second, _ = refit(self.z, self.y, first, basis, self.recipe, self.b)
        out, bias = adapt(self.w, self.b, self.z, self.y, self.recipe)
        torch.testing.assert_close(out, 0.375 * self.w + 0.125 * first + 0.5 * second)
        torch.testing.assert_close(bias, self.b)

    def test_plain_gae_respects_centered_sample_rank(self):
        args = self.w, self.b, self.z, self.y
        limited = replace(self.recipe, rank=len(self.y) - 1)
        torch.testing.assert_close(
            adapt(*args, self.recipe, method="GAE", profile="llama"),
            adapt(*args, limited, method="GAE", profile="llama"),
        )

    def test_id_and_medical(self):
        recipe = Recipe(2, 0.1, 0, "id", "free", (0, 1))
        args = self.w, self.b, self.z, self.y, recipe
        with self.assertRaises(ValueError):
            adapt(*args)
        for w, b in (
            adapt(*args, id_targets=torch.randn(17, 8)),
            adapt(*args, method="GAE", profile="medical"),
        ):
            torch.testing.assert_close(w @ self.z.mean(0) + b, self.y.mean(0))

    def test_deletion_by_effect_and_empty_vector(self):
        code = torch.tensor([2.0, 1.0, 0.0])
        decoder = torch.tensor([[1.0, 4.0, 0.0]]), torch.tensor([3.0])
        curve = deletion_curve(code, decoder, lambda h: h[:, 0])
        self.assertEqual(curve, [9.0, 0.0, 5.0] + [0.0] * 7)
