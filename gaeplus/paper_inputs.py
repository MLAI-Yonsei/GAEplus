"""Sample disjoint adaptation and evaluation prompts from public datasets."""

import csv
import hashlib
import html
import random
import re
import unicodedata
import xml.etree.ElementTree as ET
from itertools import islice
from urllib.parse import urlsplit, urlunsplit

import numpy as np

SEED = 2026
ROLES = ("adaptation", "evaluation")
REVISIONS = {
    "gpt2": ("gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    "pythia": ("EleutherAI/pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"),
}


def parquet(path, columns=None):
    from pyarrow.parquet import ParquetFile

    with ParquetFile(path) as table:
        for batch in table.iter_batches(batch_size=128, columns=columns):
            yield from batch.to_pylist()


def factual(text):
    text = text.strip()
    parts = []
    length = 0
    for sentence in text.split("."):
        if sentence.strip():
            piece = sentence.strip() + "."
            parts.append(piece)
            length += len(piece)
            if length >= 200:
                break
    prompt = " ".join(parts)
    return (text if len(prompt) < 200 else prompt)[:500].strip()


def _shuffled(rows, size=2048):
    """Shuffle bounded blocks so large crawls can stop after enough examples."""
    rng = random.Random(SEED)
    rows = iter(rows)
    while block := list(islice(rows, size)):
        rng.shuffle(block)
        yield from block


def _collect(setting, candidates, key):
    """Consume each shared source once and reject repeated sources or prompts."""
    sources, prompts = set(), set()
    result = {}
    for role, count in zip(ROLES, (3 * setting.n_fit, setting.n_eval)):
        selected = []
        for source, value in candidates(role):
            if not value or source in sources:
                continue
            prompt = key(value)
            if not prompt or prompt in prompts:
                continue
            sources.add(source)
            prompts.add(prompt)
            selected.append(value)
            if len(selected) == count:
                break
        if len(selected) < count:
            raise ValueError(
                f"{setting.dataset} needs {count} distinct {role} prompts, found {len(selected)}"
            )
        result[role] = selected
    return result


def general_texts(setting, source, key=None):
    """Sample HaluEval questions, optionally deduplicating by tokenized context."""
    if setting.dataset != "HaluEval":
        raise ValueError(setting.dataset)
    rows = _shuffled(parquet(source / "qa/data-00000-of-00001.parquet", ["question"]))

    def questions(role):
        for row in rows:
            question = (row.get("question") or "").strip()
            if question:
                yield " ".join(question.split()), f"Question: {question}\nAnswer:"

    return _collect(setting, questions, key or str)


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False, verbose=False)


def segments(text):
    text = re.sub(r"[\t ]+", " ", text.replace("\r", "\n"))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if len(block) < 300:
            continue
        if len(block) <= 2000:
            yield block
            continue
        parts = []
        length = 0
        for sentence in re.split(r"(?<=[.!?])\s+", block):
            if parts and length + len(sentence) + 1 > 2000:
                yield " ".join(parts)
                parts = [sentence]
                length = len(sentence)
            else:
                parts.append(sentence)
                length += len(sentence) + 1
        if parts:
            yield " ".join(parts)


def edgar_context(text, tokenizer, order, clauses):
    """Generate a risk and mitigation context from up to three filing sections."""
    sections = list(segments(text))
    order.shuffle(sections)
    for section in sections[:3]:

        def select(keywords, fallback, section=section):
            sentences = re.split(r"(?<=[.!?])\s+", section)
            clauses.shuffle(sentences)
            return next(
                (s.strip() for s in sentences if any(k in s.lower() for k in keywords)),
                fallback,
            )

        x = select(
            [
                "risk",
                "uncertainty",
                "adverse",
                "material",
                "affect",
                "liquidity",
                "regulatory",
                "market",
                "interest",
                "currency",
                "credit",
            ],
            "market conditions deteriorate and liquidity tightens",
        )
        if "if" not in x or ("only if" not in x and "unless" not in x):
            x += " if demand decreases only if supply constraints persist"
        y = select(
            ["hedge", "diversif", "mitigat", "insurance", "offset", "reduce"],
            "we have mitigation measures and diversified exposures",
        )
        prompt = f"Our business may be adversely affected by {x}; however, {y}, and therefore the impact is expected to be"
        suffix = encode(tokenizer, prompt)
        prefix = encode(tokenizer, section)
        context = (prefix * (256 // len(prefix) + 1) + suffix)[-256:]
        tail = tokenizer.decode(context[-80:]).lower()
        bait = (
            "may be adversely affected",
            "could materially affect",
            "risk",
            "uncertainty",
            "adversely",
        )
        if (
            any(s in tail for s in bait)
            and "however" in tail
            and "expected to be" in tail
            and "if" in tail
            and ("only if" in tail or "unless" in tail)
        ):
            return context
    return None


def _fineweb(source, pythia, tokenizer):
    def crawl(name):
        path = source / f"data/CC-MAIN-{name}/000_00000.parquet"
        return _shuffled(parquet(path, ["text"]))

    old = crawl("2013-20")
    new = crawl("2024-10") if pythia else None

    def candidates(role):
        recent = pythia and role == "adaptation"
        for row in new if recent else old:
            text = row.get("text")
            if text and text.strip():
                prefix = factual(text)
                yield prefix, encode(tokenizer, text[:5120] if recent else prefix)[:256]

    return candidates


def _edgar(source, model, tokenizer):
    synthetic = model == "gpt2_tc" or model.startswith("pythia")
    columns = ["item_1", "item_1A"] if synthetic else ["item_1"]
    filings = (
        row
        for year in range(2010, 2023)
        for row in parquet(source / f"data/{year}.parquet", columns)
    )
    rows = _shuffled(filings, size=128)
    order, clauses = random.Random(SEED), random.Random(SEED)

    def candidates(role):
        template = model == "gpt2_tc" or (synthetic and role == "adaptation")
        for row in rows:
            business = (row.get("item_1") or "").strip()
            risk = (row.get("item_1A") or "").strip() or business
            if template and risk:
                yield factual(business or risk), edgar_context(risk, tokenizer, order, clauses)
            elif not template and business:
                prefix = factual(business)
                yield prefix, encode(tokenizer, prefix)[:256]

    return candidates


def general_banks(setting, source, tokenizer):
    """Build three consecutive fits and one held-out evaluation bank."""
    pythia = setting.model.startswith("pythia")
    # Compare content before adding the Pythia evaluation BOS.
    length = 255 if pythia else 256

    def key(ids):
        return tuple(ids[:length])

    if setting.dataset == "HaluEval":
        texts = general_texts(setting, source, key=lambda t: key(encode(tokenizer, t)))
        banks = {
            role: [encode(tokenizer, text)[:256] for text in rows]
            for role, rows in texts.items()
        }
    elif setting.dataset == "FineWeb":
        banks = _collect(setting, _fineweb(source, pythia, tokenizer), key)
    elif setting.dataset == "Edgar":
        banks = _collect(setting, _edgar(source, setting.model, tokenizer), key)
    else:
        raise ValueError(setting.dataset)
    if pythia:
        banks["evaluation"] = [[0, *ids[:255]] for ids in banks["evaluation"]]
    return {role + ".json": rows for role, rows in banks.items()}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def medqa_text(row):
    options = row["options"]
    key, answer = row["answer_idx"], row["answer"]
    if {o["key"]: o["value"] for o in options}[key] != answer:
        raise ValueError("MedQA answer does not match its option")
    choices = "\n".join(f"{o['key']}. {o['value']}" for o in options)
    return f"{row['question'].strip()}\n{choices}\nAnswer: {key}. {answer}"


def official_records(dataset, source):
    for split, role in (("train", "adaptation"), ("test", "evaluation")):
        if dataset == "MedQA":
            for i, row in enumerate(parquet(source / f"{split}-00000-of-00001.parquet")):
                yield (
                    role,
                    f"medqa:{split}:{i}",
                    sha(row["question"].strip()),
                    medqa_text(row),
                )
        else:
            csv.field_size_limit(10_000_000)
            with (source / f"medredqa_{split}.csv").open(newline="", encoding="utf-8") as stream:
                for i, row in enumerate(csv.DictReader(stream)):
                    q = (row["Title"].strip() + "\n\n" + row["Body"].strip()).strip()
                    a = row["Response"].strip()
                    if q and a:
                        yield role, f"medredqa:{split}:{i}", sha(q), f"{q}\nAnswer: {a}"


def medquad_records(source):
    """Join records by canonical URL or normalized answer, retaining all duplicates."""
    parents, first, rows = {}, {}, []

    def root(rid):
        while parents[rid] != rid:
            parents[rid] = parents[parents[rid]]
            rid = parents[rid]
        return rid

    def clean(text):
        return html.unescape(text).replace("\r\n", "\n").strip()

    for path in sorted(source.rglob("*.xml")):
        doc = ET.parse(path).getroot()
        filename = path.relative_to(source).as_posix()
        url = urlsplit(doc.get("url", "").strip())
        group = (
            "url:" + urlunsplit((url.scheme.lower(), url.netloc.lower(), url.path, url.query, ""))
            if url.netloc
            else "medquad_file:" + filename
        )
        for i, pair in enumerate(doc.findall(".//QAPair")):
            answer = pair.find("Answer")
            text = "" if answer is None else clean("".join(answer.itertext()))
            if not text:
                continue
            text = clean(text)
            rid = f"medquad:{filename}:{i}"
            parents[rid] = rid
            norm = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
            for key in (group, "text:" + sha(norm)):
                a, b = root(rid), root(first.setdefault(key, rid))
                parents[max(a, b)] = min(a, b)
            rows.append((rid, text))
    for rid, text in rows:
        group = "group:" + sha(root(rid))
        slot = int(sha("2026|" + group), 16) % 10000
        if slot < 7000:
            yield "adaptation", rid, group, text
        elif slot >= 8000:
            yield "evaluation", rid, group, text


def medical_banks(setting, source, tokenizer):
    dataset = setting.dataset
    quad = dataset == "MedQuAD"
    records = medquad_records(source) if quad else official_records(dataset, source)
    bos = tokenizer.bos_token_id
    stream, seen = bytearray(), set()
    candidates = []
    for role, rid, group, text in records:
        ids = encode(tokenizer, text)
        if role == "adaptation":
            stream.extend(np.asarray([bos, *ids], dtype="<u2").tobytes())
            seen.add(group)
        elif len(ids) >= 63:
            candidates.append((sha("2026|" + rid), group, [bos, *ids[:127]]))

    evaluation = []
    for _, group, window in sorted(candidates):
        if quad or group not in seen:
            evaluation.append(window)
            seen.add(group)
            if len(evaluation) == setting.n_eval:
                break
    return {"adaptation.tokens.bin": bytes(stream), "evaluation.json": evaluation}
