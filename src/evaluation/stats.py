"""Percentile confidence intervals with group-level bootstrap resampling."""

import csv
import math
import random
from collections import defaultdict
from pathlib import Path


def load_grouped_predictions(predictions_path, emails_path):
    """Join predictions to their original leakage groups by stable message ID."""
    with Path(emails_path).open(encoding="utf-8-sig", newline="") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            if not row.get("group_id", "").strip() or not row.get("id", "").strip():
                raise ValueError("Each email needs an id and group_id")
            if row["id"] in groups:
                raise ValueError("Repeated email id")
            groups[row["id"]] = row["group_id"]
    with Path(predictions_path).open(encoding="utf-8-sig", newline="") as stream:
        result, seen = [], set()
        for row in csv.DictReader(stream):
            key = row["id"]
            if key in seen or key not in groups:
                raise ValueError("Repeated or unmatched prediction id")
            if row.get("group_id") and row["group_id"] != groups[key]:
                raise ValueError("Prediction group_id disagrees with dataset")
            seen.add(key)
            result.append(dict(row, group_id=groups[key]))
    return result


def cluster_resamples(rows, *, n_resamples=1000, seed=42):
    """Draw G clusters with replacement, retaining every row of each draw."""
    if n_resamples < 1:
        raise ValueError("A positive number of resamples is required")
    clusters = defaultdict(list)
    for row in rows:
        group = row.get("group_id")
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Missing group_id. Join predictions with the dataset first.")
        clusters[group].append(row)
    if len(clusters) < 2:
        raise ValueError("At least two independent groups are required")
    population = [clusters[g] for g in sorted(clusters)]
    rng = random.Random(seed)
    for _ in range(n_resamples):
        drawn = rng.choices(population, k=len(population))
        yield [row for cluster in drawn for row in cluster]


def _quantile(ordered, probability):
    position = (len(ordered) - 1) * probability
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def cluster_bootstrap_ci(rows, metric, *, confidence=0.95, n_resamples=1000, seed=42):
    """Evaluate a scalar metric on whole clusters. Return None for undefined bounds.

    The callable receives a list of row mappings. Return None or NaN for
    an undefined metric, for example recall in a draw without positives.
    """
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between zero and one")
    rows = list(rows)
    estimates = []
    for sample in cluster_resamples(rows, n_resamples=n_resamples, seed=seed):
        value = metric(sample)
        if value is not None and math.isfinite(value):
            estimates.append(float(value))
    point = metric(rows)
    if point is None or not math.isfinite(point):
        point = None
    lo = hi = None
    if point is not None and len(estimates) >= 2:
        estimates.sort()
        tail = (1 - confidence) / 2
        lo, hi = _quantile(estimates, tail), _quantile(estimates, 1 - tail)
    return {
        "estimate": float(point) if point is not None else None,
        "lower": lo, "upper": hi, "confidence": confidence,
        "n_groups": len({r["group_id"] for r in rows}),
        "n_resamples": n_resamples, "valid_resamples": len(estimates), "seed": seed,
    }
