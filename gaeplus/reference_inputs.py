"""ID reference prompts for the Table 2 second-moment estimate."""

import io
import json


def documents(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as f:
            for batch in f.iter_batches(batch_size=128, columns=["text"]):
                yield from batch.column(0).to_pylist()
    elif path.name.endswith(".jsonl.zst"):
        with pa.input_stream(str(path), compression="zstd") as stream:
            for line in io.TextIOWrapper(stream, encoding="utf-8"):
                yield json.loads(line)["text"]
    else:
        raise ValueError("Use the original OpenWebText .parquet or Pile .jsonl.zst shard")


def reference_bank(setting, path, tokenizer):
    """Take the first 2,000 documents with at least 127 tokens, in file order."""
    bos = 50256 if setting.model.startswith("gpt2") else 0
    rows = []
    for text in documents(path):
        ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        if len(ids) >= 127:
            rows.append([bos, *ids[:127]])
            if len(rows) == 2000:
                break
    if len(rows) < 2000:
        raise ValueError("Insufficient ID documents for the reference bank")
    return rows
