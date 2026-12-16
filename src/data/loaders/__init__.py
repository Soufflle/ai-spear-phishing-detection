"""Load only explicitly configured datasets."""

import json
from pathlib import Path

from src.generation.personas import PERSONA_IDS
from src.generation.scenarios import SCENARIO_IDS

from .champa_csv import champa_csv
from .ephishllm import ephishllm
from .nazario_mbox import nazario_mbox
from .record import Email


def generated_jsonl(path: Path, source: str):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                fields = ("id", "generator", "persona_id", "scenario_id")
                if not all(isinstance(row[k], str) and row[k].strip() for k in fields):
                    raise ValueError("missing identifiers")
                if type(row["label"]) is not int or row["label"] not in (0, 1):
                    raise ValueError("invalid label")
                if row["persona_id"] not in PERSONA_IDS or row["scenario_id"] not in SCENARIO_IDS:
                    raise ValueError("Unknown or held-out study group")
                if row["generator"].strip().casefold() in {"human", "ceas_08", "ephishllm", "fixture"}:
                    raise ValueError("invalid generator")
                if not all(isinstance(row[k], str) for k in ("subject", "body")):
                    raise ValueError("invalid text")
                yield Email(row["subject"], row["body"], row["label"], source,
                            row["generator"].strip(), row["id"].strip(),
                            (row["persona_id"].strip(), row["scenario_id"].strip()))
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"Invalid generated record at {path}:{number}") from exc


LOADERS = {
    "champa_csv": champa_csv,
    "nazario_mbox": nazario_mbox,
    "generated_jsonl": generated_jsonl,
    "ephishllm": ephishllm,
}
EXTERNAL = {"ceas_08", "ephishllm"}


def load_sources(sources):
    seen_ids = set()
    for spec in sources:
        loader = LOADERS[spec["format"]]
        if loader != champa_csv and spec["name"] != {
            nazario_mbox: "nazario", ephishllm: "ephishllm", generated_jsonl: "generated"
        }[loader]:
            raise ValueError("Source name does not match loader")
        if not spec["paths"]:
            raise ValueError(f"No paths for {spec['name']}")
        for filename in spec["paths"]:
            path = Path(filename)
            if not path.is_file():
                raise FileNotFoundError(f"Missing input {path}. See data/README.md")
            count = 0
            for email in loader(path, spec["name"]):
                if email.id:
                    if email.id in seen_ids:
                        raise ValueError(f"Duplicate input id in {path}")
                    seen_ids.add(email.id)
                count += 1
                yield email
            if not count:
                raise ValueError(f"No matching records in {path}")
