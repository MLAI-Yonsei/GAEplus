import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gaeplus.inputs import adaptation_batches, check_prompts, uses_stream
from gaeplus.paper_inputs import (
    factual,
    medical_banks,
    medqa_text,
    medquad_records,
)
from gaeplus.settings import Setting, settings
from prepare_paper_inputs import write_banks


class ByteTokenizer:
    bos_token_id = 0

    def encode(self, text, **kwargs):
        return list(text.encode())


class PaperInputs(unittest.TestCase):
    def test_sampling_all_tables(self):
        for table in (2, 3):
            for setting in settings(table):
                n = 3 * setting.n_fit
                pool = (
                    np.arange(n, dtype="<u2").tobytes()
                    if uses_stream(setting)
                    else [[i] for i in range(n)]
                )
                with self.subTest(name=setting.filename):
                    batches = adaptation_batches(setting, pool)
                    self.assertEqual([len(b) for b in batches], [setting.n_fit] * 3)
                    self.assertEqual(batches, adaptation_batches(setting, pool))
                    self.assertEqual({row[-1] for batch in batches for row in batch}, set(range(n)))
                    with self.assertRaisesRegex(ValueError, "needs"):
                        adaptation_batches(setting, pool[:-2])

    def test_factual_prefix(self):
        self.assertEqual(factual("   Alpha.   Beta.  "), "Alpha.   Beta.")
        self.assertEqual(factual("a" * 199 + ". Next"), "a" * 199 + ".")
        self.assertEqual(factual("b" * 800), "b" * 500)

    def test_answers_and_order(self):
        row = {
            "question": " Color? ",
            "options": [{"key": "B", "value": "Red"}, {"key": "A", "value": "Blue"}],
            "answer_idx": "B",
            "answer": "Red",
        }
        self.assertEqual(medqa_text(row), "Color?\nB. Red\nA. Blue\nAnswer: B. Red")
        with self.assertRaises(ValueError):
            medqa_text(dict(row, answer_idx="A"))

    def test_stream_and_duplicate_priority(self):
        records = [
            ("adaptation", "a", "1", "A"),
            ("adaptation", "b", "1", "B"),
            ("evaluation", "d", "1", "D" * 64),
            ("evaluation", "e", "2", "E" * 150),
            ("evaluation", "f", "3", "F" * 62),
        ]
        with patch("gaeplus.paper_inputs.official_records", return_value=records):
            banks = medical_banks(Setting("gpt2_sae", "MedQA", 128), Path("."), ByteTokenizer())
        self.assertEqual(
            np.frombuffer(banks["adaptation.tokens.bin"], "<u2").tolist(),
            [0, 65, 0, 66],
        )
        self.assertEqual(banks["evaluation.json"], [[0] + [69] * 127])
        self.assertEqual(set(banks), {"adaptation.tokens.bin", "evaluation.json"})

    def test_medical_evaluation_limit(self):
        setting = Setting("gpt2_sae", "MedQA", 128, n_eval=2)
        records = [("evaluation", str(i), str(i), "X" * 64) for i in range(3)]
        with patch("gaeplus.paper_inputs.official_records", return_value=records):
            banks = medical_banks(setting, Path("."), ByteTokenizer())
        self.assertEqual(len(banks["evaluation.json"]), setting.n_eval)

    def test_medquad_transitive_groups_and_empty_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            for i, (url, text) in enumerate(
                [
                    ("https://A/a#x", "one"),
                    ("https://a/a", "two"),
                    ("https://b/b", "TWO"),
                ]
            ):
                (source / f"{i}.xml").write_text(
                    f'<Document url="{url}"><QAPair/><QAPair><Answer>{text}</Answer></QAPair></Document>'
                )
            rows = list(medquad_records(source))
            self.assertEqual([r[3] for r in rows], ["one", "two", "TWO"])
            self.assertEqual(len({r[2] for r in rows}), 1)

    def test_bad_token_banks_are_rejected(self):
        for rows in ([[]], [[-2]], [["0"]], [1], [[False]], [[2.5]]):
            with self.assertRaises(ValueError):
                check_prompts(rows, "Evaluation", 1)

    def test_medqa_uses_only_the_two_source_files(self):
        files = []

        def rows(path):
            files.append(path.name)
            return []

        with patch("gaeplus.paper_inputs.parquet", rows):
            medical_banks(Setting("gpt2_sae", "MedQA", 128), Path("."), ByteTokenizer())
        self.assertEqual(files, ["train-00000-of-00001.parquet", "test-00000-of-00001.parquet"])

    def test_write_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_banks(root, {"evaluation.json": [[1]]})
            with self.assertRaises(FileExistsError):
                write_banks(root, {"adaptation.json": [[1]], "evaluation.json": [[2]]})
            self.assertFalse((root / "adaptation.json").exists())
