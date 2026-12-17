"""Generate paired AI emails for one generator and append them to <output_dir>/<generator>.jsonl.

Usage:
    python -m src.llmgen.run --config configs/llmgen.yaml --generator gemini-flash-lite --dry-run
    python -m src.llmgen.run --config configs/llmgen.yaml --generator gemini-flash-lite --limit 20
    python -m src.llmgen.run --config configs/llmgen.yaml --generator gemini-flash-lite

The run is resumable: finished slots are skipped, and a pair is written only when both
the phishing email and its legitimate twin passed the checks.
"""

import argparse
import datetime
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from .checks import Invalid, check_email, parse_output
from .prompts import SYSTEM, render, template_id
from .providers import Provider, ProviderError, make_provider
from .schedule import Slot, build_schedule
from .spec import Spec, load_spec

RESERVED = {"human", "fixture", "ceas_08", "ephishllm"}


def record_id(generator: str, slot: Slot, label: int) -> str:
    return f"gen-{generator}-{slot.index * 2 + label:05d}"


def done_slots(path: Path, generator: str) -> set[int]:
    labels: dict[int, set[int]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            number = int(row["id"].rsplit("-", 1)[1])
            labels.setdefault(number // 2, set()).add(row["label"])
    return {slot for slot, seen in labels.items() if seen == {0, 1}}


def generate_pair(provider: Provider, spec: Spec, slot: Slot, generator: str, settings: dict,
                  max_attempts: int, stats: Counter) -> list[dict] | None:
    persona, scenario = spec.personas[slot.persona_id], spec.scenarios[slot.scenario_id]
    rows = []
    for label in (1, 0):
        prompt = render(label, slot.template, persona, scenario, slot.tone, slot.length)
        for attempt in range(1, max_attempts + 1):
            stats[f"requests_label{label}"] += 1
            try:
                subject, body = parse_output(provider.complete(SYSTEM, prompt, slot.temperature))
                check_email(subject, body, label, scenario.placeholders)
            except Invalid as reason:
                stats[f"invalid_label{label}_{reason}"] += 1
                stats[f"invalid_{slot.scenario_id}_label{label}"] += 1
                continue
            except ProviderError as exc:
                if exc.fatal:
                    raise
                stats[f"provider_error_label{label}"] += 1
                continue
            rows.append({
                "id": record_id(generator, slot, label), "generator": generator, "label": label,
                "persona_id": slot.persona_id, "scenario_id": slot.scenario_id,
                "tone": slot.tone, "length": slot.length, "temperature": slot.temperature,
                "prompt_template_id": template_id(label, slot.template),
                "subject": subject, "body": body,
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "provider": settings["provider"], "model": settings["model"],
                "temperature_applied": settings.get("send_temperature", True),
            })
            break
        else:
            stats["failed_pairs"] += 1
            return None
    return sorted(rows, key=lambda r: r["label"])


def run(cfg: dict, generator: str, limit: int | None = None, dry_run: bool = False,
        provider: Provider | None = None, pool: str = "all") -> dict:
    if generator in RESERVED or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", generator):
        raise ValueError("Generator name must be lowercase letters, digits, '-' or '_' and not reserved")
    settings = cfg["generators"][generator]
    spec = load_spec(Path(cfg["spec"]))
    schedule = build_schedule(spec, cfg)
    out_path = Path(cfg["output_dir"]) / f"{generator}.jsonl"
    finished = done_slots(out_path, generator)
    todo = [slot for slot in schedule if slot.index not in finished and pool in ("all", slot.pool)]
    if limit is not None:
        todo = todo[:limit]
    summary = {"generator": generator, "schedule_pairs": len(schedule),
               "already_done": len(finished), "planned_now": len(todo)}
    if dry_run:
        for slot in todo[:2]:
            persona, scenario = spec.personas[slot.persona_id], spec.scenarios[slot.scenario_id]
            for label in (1, 0):
                print(f"--- slot {slot.index} {slot.group_id} label={label} {slot.tone}/{slot.length}/{slot.template}")
                print(render(label, slot.template, persona, scenario, slot.tone, slot.length))
        return summary
    provider = provider or make_provider(settings)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    written = 0
    for n, slot in enumerate(todo, 1):
        pair = generate_pair(provider, spec, slot, generator, settings, cfg["max_attempts"], stats)
        if pair:
            with out_path.open("a", encoding="utf-8") as stream:
                stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pair))
            written += 1
        if n % 25 == 0:
            print(f"{generator}: {n}/{len(todo)} slots processed, {written} pairs written")
    summary.update(written_now=written, stats=dict(sorted(stats.items())))
    stats_path = Path(cfg["stats_dir"]) / f"{generator}.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {"runs": []}
    previous["runs"].append({**summary, "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat()})
    stats_path.write_text(json.dumps(previous, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--generator", required=True)
    parser.add_argument("--limit", type=int, help="process at most this many pairs in this run")
    parser.add_argument("--pool", choices=("all", "main", "e7"), default="all",
                        help="main = s01-s12, e7 = held-out s13-s16 (test only)")
    parser.add_argument("--dry-run", action="store_true", help="print example prompts; no API calls")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    try:
        summary = run(cfg, args.generator, args.limit, args.dry_run, pool=args.pool)
    except ProviderError as exc:
        raise SystemExit(f"Stopped: {exc}") from None
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
