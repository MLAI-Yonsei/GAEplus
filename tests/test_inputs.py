import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from gaeplus.inputs import load_inputs
from gaeplus.settings import settings
from prepare_inputs import format_record, medical_stream, prepare


class Tokenizer:
    bos_token_id = eos_token_id = 50256

    def encode(self, text, **kwargs):
        return list(text.encode())


def setting(model, dataset):
    return next(
        s
        for s in settings(3 if model == "llama_sae" else 2)
        if (s.model, s.dataset) == (model, dataset)
    )


class CustomInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.assets = Path(tmp.name)
        self.train = self.assets / "train.txt"
        self.test = self.assets / "test.jsonl"
        self.test.write_text('{"question":"Q", "answer":"secret"}\n' * 1000)

    def test_formatting(self):
        self.assertEqual(format_record({"text": "web"}, "FineWeb"), "web")
        self.assertEqual(format_record({"item_1a": "risks"}, "Edgar"), "risks")
        self.assertEqual(format_record({"history": "Hi"}, "HaluEval"), "Hi\nAssistant:")
        self.assertEqual(
            format_record({"Question": "Q", "Answer": "A"}, "MedQuAD"), "Question: Q\nAnswer:"
        )
        self.assertEqual(
            format_record({"question": "Q", "options": {"A": "Red"}}, "MedQA"),
            "Question: Q\nA. Red\nAnswer:",
        )
        row = {"title": "Q", "body": "B", "response": "R"}
        self.assertEqual(
            format_record(row, "MedRedQA", include_answer=True), "Question: Q\nB\nAnswer: R"
        )

    def test_general_and_id(self):
        s = setting("pythia_tc", "HaluEval")
        s = replace(s, recipes=tuple(replace(r, shrink="id") for r in s.recipes))
        self.train.write_text("train\n" * 384)
        with self.assertRaisesRegex(ValueError, "reference"):
            prepare(s, Tokenizer(), self.assets, self.train, self.test)
        ref = self.assets / "id.txt"
        ref.write_text("id\n" * 2000)
        prepare(s, Tokenizer(), self.assets, self.train, self.test, ref)
        batches, evaluation, reference = load_inputs(s, self.assets)
        self.assertEqual([len(x) for x in batches], [128] * 3)
        self.assertEqual(len(reference), 2000)
        self.assertEqual(len(evaluation), 1000)
        self.assertEqual(bytes(evaluation[0][1:]), b"Question: Q\nAnswer:")
        (self.assets / "evaluation.json").write_text(json.dumps(evaluation[:-1]))
        with self.assertRaisesRegex(ValueError, "1000 prompts"):
            load_inputs(s, self.assets)
        with self.assertRaises(FileExistsError):
            prepare(s, Tokenizer(), self.assets, self.train, self.test, ref)

    def test_llama_repeated_sampling_and_large_bos(self):
        s = setting("llama_sae", "MedQA")
        self.train.write_text("".join(f"{i}\n" for i in range(48)))
        tok = Tokenizer()
        tok.bos_token_id = 128000
        prepare(s, tok, self.assets, self.train, self.test)
        batches, _, _ = load_inputs(s, self.assets)
        self.assertEqual([len(x) for x in batches], [16] * 3)
        self.assertEqual(load_inputs(s, self.assets)[0], batches)
        self.assertCountEqual(
            [seq for batch in batches for seq in batch],
            [[128000, *str(i).encode()] for i in range(48)],
        )

    def test_medical_prefixes(self):
        s = setting("gpt2_tc", "MedQA")
        self.train.write_text(("a" * 127 + "\n") * 4)
        prepare(s, Tokenizer(), self.assets, self.train, self.test)
        batches, _, _ = load_inputs(s, self.assets)
        self.assertEqual(batches[0][0][0], 50256)
        self.assertEqual((self.assets / "adaptation.tokens.bin").stat().st_size, 512 * 2)
        self.assertEqual(medical_stream([[258], [1]], 0, 3), b"\x02\x01\x00\x00\x01\x00\x00\x00")
        with self.assertRaisesRegex(ValueError, "uint16"):
            medical_stream([[65536]], 0, 1)
        with self.assertRaisesRegex(ValueError, "need"):
            medical_stream([[1]], 0, 3)

    def test_split_and_size_errors(self):
        s = setting("gpt2_tc", "HaluEval")
        self.train.write_text("a\n")
        with self.assertRaisesRegex(ValueError, "separate"):
            prepare(s, Tokenizer(), self.assets, self.test, self.test)
        with self.assertRaisesRegex(ValueError, "384 prompts"):
            prepare(s, Tokenizer(), self.assets, self.train, self.test)
        self.assertFalse((self.assets / "evaluation.json").exists())
