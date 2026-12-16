import csv
import json
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

from src.data.build_dataset import COLUMNS, build


def test_full_pipeline(tmp_path, monkeypatch):
    config = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)
    config["cleaning"].update(english_only=False, min_words=1)
    config["sources"] = []
    config["external_test_sources"].pop("ephishllm")
    for source, label in [("enron", 0), ("nazario", 1), ("ceas_08", 1)]:
        path = f"{source}.csv"
        with open(path, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["subject", "body", "label"])
            for i in range(20):
                writer.writerow(["", f"Message {source} {i}", label])
            if source == "ceas_08":
                writer.writerow(["", "Message enron 1", 0])
        config["sources"].append(dict(name=source, format="champa_csv", paths=[path]))

    with open("examples.jsonl", "w") as stream:
        for i in range(20):
            for label in (0, 1):
                item = dict(id=f"gen-a-{i}-{label}", label=label,
                            generator="a", persona_id=f"p{i}", scenario_id="s",
                            subject="", body=f"Sample {i} class {label}")
                stream.write(json.dumps(item) + "\n")
    config["sources"].append(dict(name="generated", format="generated_jsonl", paths=["examples.jsonl"]))
    stats = build(config)
    assert stats["total"] == 80
    assert stats["dropped"]["overlap_ceas_08"] == 1
    assert stats["external"]["ceas_08"]["by_split"] == {"test": 20}
    for counts in stats["by_group"].values():
        assert counts == {"train": 14, "val": 3, "test": 3}
    with open(config["data_path"], encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == COLUMNS
        groups = defaultdict(set)
        for row in reader:
            assert row["source"] != "ceas_08"
            groups[row["group_id"]].add(row["split"])
        assert len(groups) == 60 and all(len(s) == 1 for s in groups.values())
    assert json.loads(Path("results/data_stats.json").read_text()) == stats
    config["sources"].reverse()
    assert build(config)["data_sha256"] == stats["data_sha256"]
    config["external_test_sources"] = {}
    with pytest.raises(ValueError, match="External"):
        build(config)
