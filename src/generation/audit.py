"""Aggregate dataset checks and a reproducible list of records for manual review."""

import csv
import math
import random
import re
from pathlib import Path
from statistics import median

from .scenarios import PAIR_LABELS


def human_parity(path, settings):
    if not path or not Path(path).is_file():
        return None
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [dict(r, label=int(r["label"])) for r in csv.DictReader(stream)
                if r["generator"] == "human" and r["source"] in {"enron", "spamassassin_ham", "nazario"}]
    return parity(rows, **settings)


def parity(rows, max_rate_gap, max_median_gap, max_any_gap):
    metrics = {}
    for label in PAIR_LABELS:
        subset = [row for row in rows if row["label"] == label]
        n = len(subset)
        values = {"count": n}
        for token in ("[LINK]", "[EMAIL]"):
            present = sum(token in row["body"] or token in row["subject"] for row in subset)
            values[token] = present / n if n else None
        texts = [r["subject"] + " " + r["body"] for r in subset]
        values["any_placeholder"] = sum("[LINK]" in t or "[EMAIL]" in t for t in texts) / n if n else None
        urgent = sum(bool(re.search(r"\b(deadline|today|immediately)\b", t, re.I)) for t in texts)
        values["urgent_vocabulary"] = urgent / n if n else None
        values["median_words"] = median(len(r["body"].split()) for r in subset) if n else None
        metrics[str(label)] = values
    if not all(m["count"] for m in metrics.values()):
        return {"labels": metrics, "gaps": None, "passed": None}
    limits = {"[LINK]": max_rate_gap, "[EMAIL]": max_rate_gap, "median_words": max_median_gap}
    limits["any_placeholder"] = max_any_gap
    gaps = {k: abs(metrics["0"][k] - metrics["1"][k]) for k in limits}
    return {"labels": metrics, "gaps": gaps,
            "passed": all(gaps[k] <= limits[k] + 1e-12 for k in limits)}


def sample_ids(rows, fraction, seed):
    rng = random.Random(seed)
    selected = []
    for label in PAIR_LABELS:
        ids = sorted(row["id"] for row in rows if row["label"] == label)
        selected.extend((item, label) for item in rng.sample(ids, math.ceil(len(ids) * fraction)))
    return selected


def write_qc(path, samples, fixture):
    # Keep completed reviews intact. Use the ID to look up content locally.
    previous = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("| gen-"):
                previous[line.split("|")[1].strip()] = line
    lines = ["# Manual review queue", "",
             "Fixture only. Exclude from all experiments." if fixture else
             "Review the local JSONL record for each ID. Enter pass or fail in each column.",
             "", "Blank entries are pending. Sampling rounds up within each generator and class.",
             "", "| Record ID | Label | Label valid | Coherence | Privacy | Formatting | Placeholders |",
             "|---|---|---|---|---|---|---|"]
    for item, label in samples:
        lines.append(previous.pop(item, f"| {item} | {label} | | | | | |"))
    if not samples:
        lines.append("\nNo eligible records.")
    archived = [line for line in previous.values()
                if any(field.strip() for field in line.split("|")[3:-1])]
    if archived:
        lines.extend(["", "## Prior reviews outside the current sample", "", lines[6], lines[7]])
        lines.extend(archived)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
