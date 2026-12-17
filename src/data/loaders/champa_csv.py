import csv
from pathlib import Path

from .record import Email

# Positive labels outside Nazario can include ordinary spam.
LABELS = {"enron": {0}, "spamassassin_ham": {0}, "nazario": {1}, "ceas_08": {0, 1}}


def champa_csv(path: Path, source: str):
    allowed = LABELS[source]
    limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max(limit, path.stat().st_size))
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"label", "subject", "body"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Invalid CSV header in {path}")
            for row in reader:
                if row["label"] not in ("0", "1") or None in row or row["body"] is None:
                    raise ValueError(f"Invalid record at {path}:{reader.line_num}")
                label = int(row["label"])
                if label in allowed:
                    yield Email(row["subject"] or "", row["body"], label, source)
    finally:
        csv.field_size_limit(limit)
