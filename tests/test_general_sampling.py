import unittest
from pathlib import Path
from unittest.mock import patch

from gaeplus.paper_inputs import general_banks, general_texts
from gaeplus.settings import Setting


class ByteTokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode())


class GeneralSampling(unittest.TestCase):
    def test_halueval_disjoint_and_repeatable(self):
        rows = [{"question": f" Q{i} "} for i in range(9)] * 2
        rows.extend([{"question": None}, {"question": " "}, {"question": "Q2"}])
        setting = Setting("llama_sae", "HaluEval", 2, 3, ())
        with patch("gaeplus.paper_inputs.parquet", return_value=rows):
            texts = general_texts(setting, Path("."))
            self.assertEqual(texts, general_texts(setting, Path(".")))
        self.assertEqual(len(texts["adaptation"]), 6)
        self.assertEqual(len(texts["evaluation"]), 3)
        self.assertEqual(
            set(texts["adaptation"] + texts["evaluation"]),
            {f"Question: Q{i}\nAnswer:" for i in range(9)},
        )

    def test_duplicates_after_truncation_are_rejected(self):
        setting = Setting("gpt2_tc", "HaluEval", 1, 1, ())
        rows = [{"question": "Q" * 300 + str(i)} for i in range(4)]
        with (
            patch("gaeplus.paper_inputs.parquet", return_value=rows),
            self.assertRaisesRegex(ValueError, "3 distinct adaptation prompts, found 1"),
        ):
            general_banks(setting, Path("."), ByteTokenizer())

    def test_fineweb_shares_one_stream_or_uses_two_crawls(self):
        def rows(path, columns):
            label = "new" if "2024-10" in str(path) else "old"
            for i in range(2048):
                yield {"text": f"{label}{i}"}
            self.fail("Read past the first shuffle block")

        for model in ("gpt2_sae", "pythia_tc"):
            setting = Setting(model, "FineWeb", 1, 2, ())
            with patch("gaeplus.paper_inputs.parquet", side_effect=rows) as read:
                banks = general_banks(setting, Path("."), ByteTokenizer())
            train = [bytes(ids) for ids in banks["adaptation.json"]]
            test = [bytes(ids) for ids in banks["evaluation.json"]]
            self.assertEqual((len(train), len(test), len(set(train + test))), (3, 2, 5))
            if model == "pythia_tc":
                self.assertEqual(read.call_count, 2)
                self.assertTrue(all(t.startswith(b"new") for t in train))
                self.assertTrue(all(t.startswith(b"\x00old") for t in test))
            else:
                self.assertEqual(read.call_count, 1)
                self.assertTrue(all(t.startswith(b"old") for t in train + test))

    def test_edgar_uses_each_filing_once_across_both_formats(self):
        def rows(path, columns):
            if path.name == "2010.parquet":
                for i in range(6):
                    yield {"item_1": f"B{i}", "item_1A": f"R{i}"}

        def risk(text, *args):
            return list(text.encode())

        for model, expected in (("gpt2_sae", "BB"), ("gpt2_tc", "RR"), ("pythia_tc", "RB")):
            setting = Setting(model, "Edgar", 1, 3, ())
            with (
                patch("gaeplus.paper_inputs.parquet", rows),
                patch("gaeplus.paper_inputs.edgar_context", risk),
            ):
                banks = general_banks(setting, Path("."), ByteTokenizer())
            train = [bytes(ids).decode() for ids in banks["adaptation.json"]]
            test = [bytes(ids).decode().lstrip("\x00") for ids in banks["evaluation.json"]]
            self.assertEqual([s[0] for s in train + test], [expected[0]] * 3 + [expected[1]] * 3)
            self.assertEqual({s[1] for s in train + test}, set("012345"))
