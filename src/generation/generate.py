"""Prepare an offline paired corpus from previously labeled research records."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .audit import human_parity, parity, sample_ids, write_qc
from .clients import CorpusClient, LocalCorpus
from .clients.fixture import FixtureCorpus
from .filters import DuplicateIndex, Rejected, parse_record, validate
from .scenarios import PAIR_LABELS, SCENARIOS


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" in config:
        parent = path.parent / config.pop("extends")
        config = {**yaml.safe_load(parent.read_text(encoding="utf-8")), **config}
    return config


def pair_key(row):
    # Only metadata supplied with an existing pair is used here.
    return (row["persona_id"], row["scenario_id"], row["tone"], row["length"],
            row["temperature"], row["prompt_template_id"].rsplit("_", 1)[-1])


def group_rows(rows):
    grouped = defaultdict(dict)
    for row in rows:
        key = pair_key(row)
        if row["label"] in grouped[key]:
            raise ValueError(f"Ambiguous pair for {row['id']}")
        grouped[key][row["label"]] = row
    return grouped


def read_saved(path, name, index, settings):
    saved = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = validate(parse_record(line, name), settings)
                if row["id"] in saved:
                    raise ValueError(f"Repeated ID in {path}")
                index.accept([row])
                saved[row["id"]] = row
    return saved


def append_rows(path, rows):
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    with path.open("ab+") as stream:
        if stream.tell():
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                payload = b"\n" + payload
        stream.write(payload)


def bucket(scenario_id):
    return "e7" if SCENARIOS[scenario_id].held_out_e7 else "main"


def rejection_rates(inspected, excluded):
    return {key: {"inspected": n, "rejected": excluded[key], "rejection_rate": excluded[key] / n}
            for key, n in sorted(inspected.items())}


def import_corpus(client: CorpusClient | None, name, path, saved, index, config):
    rows = dict(saved)
    rejected, seen, meta = Counter(), Counter(), Counter()
    inspected, excluded = Counter(), Counter()
    by_scenario = defaultdict(Counter)
    rejected_by_scenario = defaultdict(Counter)
    unassigned = 0
    skipped = 0
    for line in (client.records(name) if client is not None else ()):
        try:
            row = parse_record(line, name)
        except Rejected as exc:
            rejected[str(exc)] += 1
            # A malformed record may still carry an unambiguous stratum.
            try:
                fields = json.loads(line)
            except (ValueError, TypeError):
                fields = None
            if (isinstance(fields, dict) and fields.get("generator") == name
                    and type(fields.get("label")) is int and fields["label"] in PAIR_LABELS
                    and isinstance(fields.get("scenario_id"), str)
                    and fields["scenario_id"] in SCENARIOS):
                scenario, label = fields["scenario_id"], str(fields["label"])
                inspected[label] += 1
                seen[scenario] += 1
                by_scenario[scenario][label] += 1
                excluded[label] += 1
                rejected_by_scenario[scenario][label] += 1
            else:
                unassigned += 1
            continue
        label, scenario = str(row["label"]), row["scenario_id"]
        inspected[label] += 1
        seen[scenario] += 1
        by_scenario[scenario][label] += 1
        try:
            row = validate(row, config["filters"])
        except Rejected as exc:
            rejected[str(exc)] += 1
            excluded[label] += 1
            rejected_by_scenario[scenario][label] += 1
            if str(exc) == "meta_or_refusal":
                meta[scenario] += 1
            continue
        if row["id"] in rows:
            if row != rows[row["id"]]:
                raise ValueError(f"Record changed for existing ID {row['id']}")
            skipped += 1
            continue
        rows[row["id"]] = row

    # Keep intrinsic validation separate from losses caused by a rejected twin.
    individual = {s: rejection_rates(counts, rejected_by_scenario[s])
                  for s, counts in sorted(by_scenario.items())}
    groups = group_rows(rows.values())
    order = sorted(groups)
    random.Random(config["seed"]).shuffle(order)
    targets = {name: config["target_pairs_" + name] for name in ("main", "e7")}
    complete = Counter(bucket(key[1]) for key, pair in groups.items()
                       if all(i in pair and pair[i]["id"] in saved for i in PAIR_LABELS))
    appended = 0
    for key in order:
        pair = groups[key]
        if len(pair) != 2:
            rejected["unpaired"] += 1
            for row in pair.values():
                if row["id"] not in saved:
                    excluded[str(row["label"])] += 1
                    rejected_by_scenario[key[1]][str(row["label"])] += 1
            continue
        pending = [pair[i] for i in PAIR_LABELS if pair[i]["id"] not in saved]
        pool = bucket(key[1])
        if not pending or (len(pending) == 2 and complete[pool] >= targets[pool]):
            continue
        try:
            index.accept(pending)
        except Rejected as exc:
            rejected[str(exc)] += 1
            for row in pending:
                excluded[str(row["label"])] += 1
                rejected_by_scenario[key[1]][str(row["label"])] += 1
            continue
        append_rows(path, pending)
        saved.update((r["id"], r) for r in pending)
        appended += len(pending)
        complete[pool] += 1
    return {
        "records": len(saved), "pairs": complete.total(),
        "pairs_by_pool": {key: complete[key] for key in targets},
        "unpaired_saved": len(saved) - 2 * complete.total(),
        "appended": appended, "skipped_ids": skipped, "rejection_events": rejected,
        "unassigned_rejections": unassigned,
        "individual_by_scenario_label": individual,
        "validation_by_label": rejection_rates(inspected, excluded),
        "validation_by_scenario_label": {
            scenario: rejection_rates(counts, rejected_by_scenario[scenario])
            for scenario, counts in sorted(by_scenario.items())
        },
        "meta_by_scenario": {
            key: {"inspected": count, "flagged": meta[key], "rate": meta[key] / count}
            for key, count in sorted(seen.items())
        },
        "parity": parity(list(saved.values()), **config["parity"]),
    }


def run(config, client: CorpusClient | None = None):
    fixture = config["source"] == "fixture"
    if not fixture and config["source"] != "local":
        raise ValueError("Expected a local research corpus or the test fixture")
    inputs, output = Path(config["input_dir"]), Path(config["output_dir"])
    if inputs.resolve() == output.resolve():
        raise ValueError("Input and output directories must differ")
    if client is None:
        client = FixtureCorpus() if fixture else LocalCorpus(inputs)
    sources = {p.stem for p in inputs.glob("*.jsonl")}
    saved_names = {p.stem for p in output.glob("*.jsonl")}
    names = sorted(config["generators"] or sources | saved_names)
    for name in names:
        if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name)
                or name in {"human", "ceas_08", "ephishllm"}
                or (name == "fixture") != fixture):
            raise ValueError("Invalid or reserved generator name")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate generator name")
    output.mkdir(parents=True, exist_ok=True)
    index = DuplicateIndex(seed=config["seed"], **config["dedup"])
    paths = {name: output / f"{name}.jsonl" for name in names}
    # Index every prior export before any new records are accepted.
    existing = {}
    for path in sorted(output.glob("*.jsonl")):
        existing[path.stem] = read_saved(path, path.stem, index, config["filters"])
    reports, samples, all_rows = {}, [], []
    for name in names:
        saved = existing.get(name, {})
        source = client
        if isinstance(client, LocalCorpus) and name in existing and name not in sources:
            # Retain existing data and QC totals when the import file has been archived.
            source = None
        report = import_corpus(source, name, paths[name], saved, index, config)
        reports[name] = report
        all_rows.extend(saved.values())
        samples.extend(sample_ids(saved.values(), config["qc_fraction"], config["seed"]))
    stats = {
        "source": config["source"], "seed": config["seed"], "generators": reports,
        "targets_per_generator": {"main": config["target_pairs_main"], "e7": config["target_pairs_e7"]},
        "records": len(all_rows), "qc_records": len(samples),
        "parity": parity(all_rows, **config["parity"]),
        "human_parity": human_parity(config["human_csv"], config["parity"]),
    }
    path = Path(config["stats_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_qc(Path(config["qc_path"]), samples, fixture)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    stats = run(load_config(args.config))
    print(json.dumps(stats, indent=2))
    if not stats["generators"]:
        print("No approved local JSONL inputs found. No records imported.")


if __name__ == "__main__":
    main()
