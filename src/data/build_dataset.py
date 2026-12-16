"""Build the shared email dataset from a local YAML manifest."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import yaml

from .audit import audit_by_label
from .clean import clean_with_reason
from .dedup import deduplicate
from .loaders import EXTERNAL, load_sources
from .split import balance, group_name, held_out_ids, split_groups

COLUMNS = ("id", "subject", "body", "label", "generator", "source", "split", "group_id")


def write_dataset(path, kept, splits, ratios):
    by_group = {
        group_name(label, gen): dict.fromkeys(ratios, 0)
        for label in (0, 1) for gen in ("human", "ai")
    }
    by_stratum = {}
    by_split = Counter()
    by_source = Counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row, group in kept:
            split = splits[group]
            writer.writerow((row.id, row.subject, row.body, row.label, row.generator,
                             row.source, split, row.group_id or group))
            by_group[group_name(row.label, row.generator)][split] += 1
            key = f"{row.label}/{row.generator}"
            by_stratum.setdefault(key, dict.fromkeys(ratios, 0))[split] += 1
            by_split[split] += 1
            by_source[row.source] += 1

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "data_sha256": digest,
        "audit_by_label": audit_by_label(row for row, _ in kept),
        "total": len(kept), "by_source": by_source, "by_split": by_split,
        "group_totals": {name: sum(counts.values()) for name, counts in by_group.items()},
        "by_group": by_group, "by_label_generator": by_stratum,
    }


def build(config):
    inputs = {}
    for spec in config["sources"]:
        for filename in spec["paths"]:
            with Path(filename).open("rb") as stream:
                inputs[str(filename)] = hashlib.file_digest(stream, "sha256").hexdigest()
    cleaned = []
    raw = Counter()
    rejected = Counter()
    reasons = {}
    for message in load_sources(config["sources"]):
        raw[message.source] += 1
        counts = reasons.setdefault(message.source, Counter(pretokenized=0, folder_internal_data=0))
        row, reason = clean_with_reason(message, **config["cleaning"])
        if row is None:
            rejected[message.source] += 1
            counts[reason] += 1
        else:
            cleaned.append(row)

    held_out = held_out_ids(config.get("held_out_scenario_ids", []))
    kept, drops = deduplicate(cleaned, held_out_scenario_ids=held_out, **config["dedup"])
    if not kept:
        raise ValueError("No emails retained. Check sources and filtering settings.")
    external = config["external_test_sources"]
    if set(external) != ({s["name"] for s in config["sources"]} & EXTERNAL):
        raise ValueError("External test sources must each have a separate output")
    paths = [Path(p).resolve() for p in [config["data_path"], *external.values()]]
    if len(set(paths)) != len(paths):
        raise ValueError("Dataset outputs must be distinct")
    pool = [(row, group) for row, group in kept if row.source not in EXTERNAL]
    before_sampling = Counter(group_name(row.label, row.generator) for row, _ in pool)
    # Extra test scenarios must not consume the main class caps or split quotas.
    main, extra = [], []
    for row, key in pool:
        destination = extra if row.prompt and row.prompt[1] in held_out else main
        destination.append((row, key))
    core = balance(main, config["max_per_class"], config["seed"]) + extra
    if not core:
        raise ValueError("No balanced training pool")
    drops["downsampled"] = len(pool) - len(core)
    splits = split_groups(core, config["ratios"], config["seed"], held_out)
    summary = write_dataset(paths[0], core, splits, config["ratios"])
    benchmarks = {}
    for source, filename in external.items():
        subset = [(row, group) for row, group in kept if row.source == source]
        assignments = {group: "test" for _, group in subset}
        benchmarks[source] = write_dataset(Path(filename), subset, assignments, config["ratios"])

    output = Path(config["output_dir"])
    run_dir = output / config["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    for source in external:
        drops.setdefault(f"overlap_{source}", 0)
    stats = {
        "input_sha256": inputs,
        "filter_reasons_by_source": reasons,
        "held_out_by_scenario": Counter(row.prompt[1] for row, _ in extra),
        "seed": config["seed"], "git_commit": commit,
        **summary, "external": benchmarks,
        "deduplicated_core_by_group": {k: before_sampling[k] for k in summary["by_group"]},
        "eligible_by_source": raw, "filtered_by_source": rejected, "dropped": drops,
    }
    (output / config["stats_file"]).write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print(json.dumps(build(config), indent=2))


if __name__ == "__main__":
    main()
