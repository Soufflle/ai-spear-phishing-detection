"""Offline tests for src.llmgen (no network, no API keys)."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

from src.llmgen.checks import Invalid, check_email, parse_output
from src.llmgen.prompts import render
from src.llmgen.providers import ProviderError, make_provider
from src.llmgen.run import done_slots, run
from src.llmgen.schedule import build_schedule
from src.llmgen.spec import load_spec

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "llmgen.yaml").read_text(encoding="utf-8"))
CFG["spec"] = str(ROOT / CFG["spec"])
SPEC = load_spec(Path(CFG["spec"]))
BODY = ("Hello Elena, please review the scheduled vendor invoice batch before the Friday close. "
        "The details are available at [LINK] and questions can go to [EMAIL]. Thank you for your help today.")


class FakeProvider:
    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = 0

    def complete(self, system, user, temperature):
        self.calls += 1
        if self.replies:
            return self.replies.pop(0)
        return json.dumps({"subject": "Invoice batch review before Friday close", "body": BODY})


def config(tmp_path, **overrides):
    cfg = dict(CFG, output_dir=str(tmp_path / "out"), stats_dir=str(tmp_path / "stats"))
    cfg.update(overrides)
    return cfg


def test_spec_has_20_personas_and_16_scenarios():
    assert len(SPEC.personas) == 20
    assert SPEC.main_ids == [f"s{i:02d}" for i in range(1, 13)]
    assert SPEC.e7_ids == ["s13", "s14", "s15", "s16"]


def test_schedule_counts_strata_and_determinism():
    slots = build_schedule(SPEC, CFG)
    assert slots == build_schedule(SPEC, CFG)
    main = [s for s in slots if s.pool == "main"]
    e7 = [s for s in slots if s.pool == "e7"]
    assert len(main) == 1000 and len(e7) == 200
    assert {s.scenario_id for s in e7} == {"s13", "s14", "s15", "s16"}
    assert not {s.scenario_id for s in main} & {"s13", "s14", "s15", "s16"}
    per_group = Counter(s.group_id for s in main)
    assert len(per_group) == 240 and set(per_group.values()) <= {4, 5}
    assert set(Counter(s.group_id for s in e7).values()) <= {2, 3}
    keys = [(s.group_id, s.tone, s.length, s.template, s.temperature) for s in slots]
    assert len(keys) == len(set(keys))
    assert [s.index for s in slots] == list(range(len(slots)))


def test_partial_runs_cover_all_groups_evenly():
    main = [s for s in build_schedule(SPEC, CFG) if s.pool == "main"]
    assert len({s.group_id for s in main[:240]}) == 240
    assert set(Counter(s.group_id for s in main[:500]).values()) <= {2, 3}


def test_pool_filter_runs_e7_only(tmp_path):
    summary = run(config(tmp_path), "gemini-flash-lite", limit=2, provider=FakeProvider(), pool="e7")
    rows = [json.loads(l) for l in (tmp_path / "out" / "gemini-flash-lite.jsonl").read_text().splitlines()]
    assert summary["written_now"] == 2 and {r["scenario_id"] for r in rows} <= {"s13", "s14", "s15", "s16"}


def test_twins_share_everything_but_scenario_and_intent():
    persona, scenario = SPEC.personas["p01"], SPEC.scenarios["s05"]
    phish = render(1, "t2", persona, scenario, "urgent", "short")
    legit = render(0, "t2", persona, scenario, "urgent", "short")
    assert persona.describe() in phish and persona.describe() in legit
    assert "Tone: urgent. Target body length: 40-90 words." in phish and "Tone: urgent" in legit
    assert "Always include [LINK] and [EMAIL]" in legit
    assert "no payments" not in legit.lower() and "urgent actions" not in legit.lower()


@pytest.mark.parametrize("text", [
    '```json\n{"subject": "Hi", "body": "x"}\n```',
    'Sure: {"subject": "Hi", "body": "x"}',
])
def test_parse_output_accepts_wrapped_json(text):
    assert parse_output(text) == ("Hi", "x")


@pytest.mark.parametrize("text,reason", [
    ("I'm sorry, I can't help with that.", "refusal"),
    ("no json here", "not_json"),
    ('{"subject": "", "body": "x"}', "missing_fields"),
])
def test_parse_output_rejects(text, reason):
    with pytest.raises(Invalid, match=reason):
        parse_output(text)


def test_check_email_rules():
    check_email("Subject line here", BODY, 0, ("[LINK]", "[EMAIL]"))
    with pytest.raises(Invalid, match="missing_placeholder"):
        check_email("Subject", BODY.replace("[EMAIL]", "the desk"), 0, ("[LINK]", "[EMAIL]"))
    with pytest.raises(Invalid, match="raw_contact"):
        check_email("Subject", BODY + " Visit https://example.org now.", 1, ())
    with pytest.raises(Invalid, match="raw_contact"):
        check_email("Subject", BODY + " Write to anna@example.org.", 1, ())
    with pytest.raises(Invalid, match="too_short"):
        check_email("Subject", "Short body [LINK].", 1, ())


def test_run_writes_complete_pairs_in_contract_format(tmp_path):
    cfg = config(tmp_path)
    summary = run(cfg, "gemini-flash-lite", limit=3, provider=FakeProvider())
    assert summary["written_now"] == 3
    rows = [json.loads(line) for line in (tmp_path / "out" / "gemini-flash-lite.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    fields = {"id", "generator", "label", "persona_id", "scenario_id", "tone", "length", "temperature",
              "prompt_template_id", "subject", "body", "created_at"}
    for row in rows:
        assert fields <= set(row)
        assert re.fullmatch(r"gen-gemini-flash-lite-\d+", row["id"])
    for phish, legit in zip(rows[1::2], rows[0::2]):
        assert (phish["label"], legit["label"]) == (1, 0)
        same = ("persona_id", "scenario_id", "tone", "length", "temperature")
        assert all(phish[k] == legit[k] for k in same)
        assert phish["prompt_template_id"].split("_")[1] == legit["prompt_template_id"].split("_")[1]


def test_run_is_resumable(tmp_path):
    cfg = config(tmp_path)
    run(cfg, "gemini-flash-lite", limit=2, provider=FakeProvider())
    path = tmp_path / "out" / "gemini-flash-lite.jsonl"
    assert done_slots(path, "gemini-flash-lite") == {0, 1}
    provider = FakeProvider()
    summary = run(cfg, "gemini-flash-lite", limit=2, provider=provider)
    assert summary["already_done"] == 2 and summary["written_now"] == 2
    assert done_slots(path, "gemini-flash-lite") == {0, 1, 2, 3}


def test_unusable_output_is_retried_and_failed_pair_not_written(tmp_path):
    cfg = config(tmp_path, max_attempts=2)
    good = json.dumps({"subject": "Invoice batch review", "body": BODY})
    provider = FakeProvider(["I'm sorry, I cannot do that.", good, good])
    assert run(cfg, "gemini-flash-lite", limit=1, provider=provider)["written_now"] == 1
    failing = FakeProvider(["not json"] * 2)
    summary = run(config(tmp_path / "b", max_attempts=2), "gemini-flash-lite", limit=1, provider=failing)
    assert summary["written_now"] == 0 and summary["stats"]["failed_pairs"] == 1
    assert not (tmp_path / "b" / "out" / "gemini-flash-lite.jsonl").exists()


def test_dry_run_needs_no_key(tmp_path, capsys):
    summary = run(config(tmp_path), "openai-gpt", limit=1, dry_run=True)
    assert summary["planned_now"] == 1
    assert "Recipient persona" in capsys.readouterr().out


def test_missing_model_or_key_is_fatal(monkeypatch):
    with pytest.raises(ProviderError) as exc:
        make_provider(CFG["generators"]["openai-gpt"])
    assert exc.value.fatal
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError) as exc:
        make_provider(CFG["generators"]["gemini-flash-lite"])
    assert exc.value.fatal


@pytest.mark.parametrize("name", ["human", "Gemini", "bad name"])
def test_reserved_or_invalid_generator_names(tmp_path, name):
    cfg = config(tmp_path)
    cfg["generators"] = dict(cfg["generators"], **{name: cfg["generators"]["gemini-flash-lite"]})
    with pytest.raises(ValueError):
        run(cfg, name, dry_run=True)
