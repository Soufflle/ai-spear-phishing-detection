import json
from pathlib import Path

from .record import Email


def ephishllm(path: Path, source: str):
    # The public release has language codes but no row-level generator names.
    for row in json.loads(path.read_text(encoding="utf-8-sig")):
        if row["Language"].casefold() not in {"en", "english"}:
            continue
        if type(row["type"]) is not int or row["type"] not in (0, 1):
            raise ValueError(f"Unexpected E-PhishLLM type in {path}")
        yield Email(row["Subject"] or "", row["Body"] or "", row["type"], source, "ephishllm")
