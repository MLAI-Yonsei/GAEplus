import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gaeplus.llama_inputs import llama_banks
from gaeplus.reference_inputs import reference_bank
from gaeplus.settings import settings


class ByteTokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode())


class LlamaTokenizer:
    def token_to_id(self, token):
        return 128000 if token == "<|begin_of_text|>" else None

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("BOS is added separately")
        return SimpleNamespace(ids=list(text.encode()))


class PaperBanks(unittest.TestCase):
    def test_llama_medqa_samples_train_and_test_without_replacement(self):
        setting = next(s for s in settings(3) if s.dataset == "MedQA")
        setting = replace(setting, n_fit=2, n_eval=3)
        source = Path("medqa")

        def rows(path):
            split = {
                source / "train-00000-of-00001.parquet": "train",
                source / "test-00000-of-00001.parquet": "test",
            }[path]
            for i in range(12):
                yield {
                    "question": f" {split} {i}? ",
                    "options": [{"key": "A", "value": "Blue"}, {"key": "B", "value": "Red"}],
                    "answer_idx": "B",
                    "answer": "Red",
                }

        with (
            patch("gaeplus.llama_inputs.parquet", rows),
            patch("tokenizers.Tokenizer.from_file", return_value=LlamaTokenizer()),
        ):
            banks = llama_banks(setting, source, "tokenizer.json")
            self.assertEqual(llama_banks(setting, source, "tokenizer.json"), banks)
            with self.assertRaisesRegex(ValueError, "13 test rows"):
                llama_banks(replace(setting, n_eval=13), source, "tokenizer.json")

        self.assertEqual(set(banks), {"adaptation.json", "evaluation.json"})
        for name, split, count in (("adaptation.json", "train", 6), ("evaluation.json", "test", 3)):
            batch = banks[name]
            self.assertEqual(len(batch), count)
            self.assertEqual(len(set(map(tuple, batch))), count)
            for row in batch:
                self.assertEqual(row[0], 128000)
                text = bytes(row[1:]).decode()
                self.assertTrue(text.startswith(split + " "))
                self.assertTrue(text.endswith("?\nA. Blue\nB. Red\nAnswer: B. Red"))

    def test_llama_halueval_preserves_order_and_truncates_after_bos(self):
        setting = next(s for s in settings(3) if s.dataset == "HaluEval")
        setting = replace(setting, n_fit=1, n_eval=1)
        texts = {"adaptation": ["B", "C", "A"], "evaluation": ["x" * 150]}
        with (
            patch("gaeplus.llama_inputs.general_texts", return_value=texts) as sample,
            patch("tokenizers.Tokenizer.from_file", return_value=LlamaTokenizer()),
        ):
            banks = llama_banks(setting, Path("qa"), "tokenizer.json")
        sample.assert_called_once_with(setting, Path("qa"))
        self.assertEqual(banks["adaptation.json"], [[128000, i] for i in b"BCA"])
        self.assertEqual(banks["evaluation.json"], [[128000] + [ord("x")] * 127])

    def test_reference_banks_skip_short_documents(self):
        s = next(s for s in settings(2) if s.model == "gpt2_sae")
        docs = ["skip"] + ["a" * 130] * 2000 + ["b" * 127]
        with patch("gaeplus.reference_inputs.documents", return_value=docs):
            self.assertEqual(
                reference_bank(s, None, ByteTokenizer()), [[50256] + [97] * 127] * 2000
            )

    def test_reference_banks_require_2000_eligible_documents(self):
        s = next(s for s in settings(2) if s.model == "pythia_sae")
        with (
            patch("gaeplus.reference_inputs.documents", return_value=["a" * 126] * 2000),
            self.assertRaisesRegex(ValueError, "Insufficient ID documents"),
        ):
            reference_bank(s, None, ByteTokenizer())
