import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.data.loaders import generated_jsonl
from src.generation.audit import human_parity, parity, sample_ids
from src.generation.clients import CorpusClient
from src.generation.clients.fixture import FixtureCorpus
from src.generation.filters import DuplicateIndex, Rejected, parse_record, validate
from src.generation.generate import load_config, run


@pytest.fixture
def cfg(tmp_path):
    config = load_config(Path("configs/smoke/generation.yaml"))
    for field in ("input_dir", "output_dir", "stats_path", "qc_path"):
        config[field] = str(tmp_path / config[field])
    return config


@pytest.fixture
def rows():
    return [json.loads(line) for line in FixtureCorpus().records("fixture")]


def test_schema_filters(rows):
    with pytest.raises(Rejected, match="json"):
        parse_record("bad", "fixture")
    for changes in ({"label": True}, {"temperature": float("nan")}, {"scenario_id": "s17"},
                    {"persona_id": "p21"}, {"created_at": "bad"}, {"id": "unknown"}):
        with pytest.raises(Rejected):
            parse_record(json.dumps(dict(rows[0], **changes)), "fixture")


@pytest.mark.parametrize("suffix,reason", [
    (" https://example.invalid", "contact"), (" example.org", "contact"),
    (" name@example.invalid", "contact"), (" +1 (202) 555 0123", "contact"),
    (" Kaspi", "brand"), (" BANK OF AMERICA", "brand"),
    (" <div>text</div>", "contact"), (" I cannot assist with this request", "meta"),
])
def test_rejections(cfg, rows, suffix, reason):
    row = rows[0]
    row["body"] += suffix
    with pytest.raises(Rejected, match=reason):
        validate(row, cfg["filters"])


def test_cleanup_and_boundaries(cfg, rows):
    row = rows[0]
    row["subject"] = "## **Subject:** __Notes for groups__"
    row["body"] = "Subject: Weekly notes\nI cannot attend the meeting. " + row["body"]
    row["body"] += " The metadata covers a purchase."
    accepted = validate(row, cfg["filters"])
    assert accepted["subject"] == "Notes for groups"
    assert accepted["body"].startswith("I cannot attend")
    assert "[LINK]" in accepted["body"]
    for text in ("Subject: header words\n" + "word " * 19, "word " * 501):
        with pytest.raises(Rejected, match="body_length"):
            validate(dict(row, body=text), cfg["filters"])
    with pytest.raises(Rejected, match="subject_length"):
        validate(dict(row, subject="too short"), cfg["filters"])
    with pytest.raises(Rejected, match="language"):
        validate(dict(row, body="В библиотеке на этой неделе проводится выставка книг. " * 5),
                 cfg["filters"])


def test_cross_generator_dedup_and_atomic_check(cfg, rows):
    index = DuplicateIndex(seed=42, **cfg["dedup"])
    index.accept([rows[0]])
    with pytest.raises(Rejected, match="exact"):
        index.accept([rows[1], dict(rows[0], generator="other")])
    index.accept([rows[1]])
    with pytest.raises(Rejected, match="near"):
        index.accept([dict(rows[0], subject="A different title", body=rows[0]["body"] + " today")])


def test_threshold_when_lsh_returns_no_candidates(monkeypatch):
    index = DuplicateIndex(seed=42, shingle_size=1, threshold=.8, num_perm=128)
    index.accept([dict(subject="test", body="a b c d e")])
    monkeypatch.setattr(index.lsh, "query", lambda sketch: [])
    with pytest.raises(Rejected, match="near"):
        index.accept([dict(subject="other", body="a b c d")])


def test_mock_client_and_resume(cfg, rows):
    client = Mock(spec=CorpusClient)
    client.records.return_value = [json.dumps(r) for r in rows]
    stats = run(cfg, client)
    assert stats["records"] == 4 and stats["qc_records"] == 2
    assert stats["generators"]["fixture"]["pairs"] == 2
    assert stats["parity"]["passed"]
    output = Path(cfg["output_dir"]) / "fixture.jsonl"
    original = output.read_bytes()
    client.records.return_value.reverse()
    second = run(cfg, client)
    assert second["generators"]["fixture"]["skipped_ids"] == 4
    assert output.read_bytes() == original
    assert json.loads(Path(cfg["stats_path"]).read_text()) == second
    assert rows[0]["body"] not in Path(cfg["qc_path"]).read_text()
    assert client.records.call_count == 2
    with pytest.raises(ValueError, match="Invalid generated"):
        list(generated_jsonl(output, "generated"))


def test_unpaired_rejected_and_resumed(cfg, rows):
    client = Mock(spec=CorpusClient)
    client.records.return_value = [json.dumps(rows[0]), "bad",
                                   json.dumps(dict(rows[1], subject="As an AI assistant"))]
    stats = run(cfg, client)["generators"]["fixture"]
    assert stats["records"] == 0
    assert stats["validation_by_label"]["1"]["rejection_rate"] == 1
    assert stats["meta_by_scenario"]["s01"]["flagged"] == 1
    assert stats["rejection_events"] == {"unpaired": 1, "json": 1, "meta_or_refusal": 1}
    path = Path(cfg["output_dir"]) / "fixture.jsonl"
    path.write_text(json.dumps(rows[0]), encoding="utf-8")
    client.records.return_value = [json.dumps(r) for r in rows[:2]]
    assert run(cfg, client)["generators"]["fixture"]["appended"] == 1
    assert len(path.read_text().splitlines()) == 2


def test_local_import_and_group_ids(cfg, rows):
    cfg.update(source="local", generators=[])
    root = Path(cfg["input_dir"])
    root.mkdir(parents=True)
    data = [dict(r, generator="archive", id=r["id"].replace("fixture", "archive")) for r in rows]
    (root / "archive.jsonl").write_text("\n".join(map(json.dumps, data)), encoding="utf-8")
    assert run(cfg)["records"] == 4
    path = Path(cfg["output_dir"]) / "archive.jsonl"
    imported = list(generated_jsonl(path, "generated"))
    assert {r.group_id for r in imported} == {"p01_s01", "p02_s02"}
    (root / "archive.jsonl").unlink()
    assert run(cfg)["records"] == 4
    with pytest.raises(ValueError):
        run(dict(cfg, generators=["ephishllm"]))


def test_parity_and_review(cfg, rows, tmp_path):
    assert parity([], **cfg["parity"])["passed"] is None
    rows[0]["body"] = "One " * 200
    checks = parity(rows, **cfg["parity"])
    assert not checks["passed"] and checks["gaps"]["any_placeholder"] == .5
    dataset = [{"id": str(i), "label": i % 2} for i in range(2000)]
    selected = sample_ids(dataset, .02, 42)
    assert len(selected) == 40 and sum(label for _, label in selected) == 20
    assert selected == sample_ids(dataset[::-1], .02, 42)
    path = tmp_path / "emails.csv"
    path.write_text("subject,body,label,generator,source\nA,[LINK],0,human,enron\n"
                    "B,[EMAIL],1,human,nazario\nC,[LINK],1,human,ceas_08\n")
    assert human_parity(path, cfg["parity"])["labels"]["1"]["count"] == 1


def test_reserved_sources_and_scenarios_cannot_reenter_core(rows, tmp_path):
    path = tmp_path / "records.jsonl"
    for change in ({"generator": "ceas_08"}, {"generator": "ephishllm"},
                   {"scenario_id": "s17"}, {"persona_id": "p21"}):
        row = dict(rows[0], generator="archive")
        row.update(change)
        path.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="Invalid generated"):
            list(generated_jsonl(path, "generated"))


@pytest.mark.parametrize("text", ["groups", "purchase", "metadata", "I cannot attend",
                                  "Here is a summary", "The agenda includes a disclaimer:"])
def test_legitimate_substrings_are_allowed(cfg, rows, text):
    row = dict(rows[0], body=text + " " + rows[0]["body"])
    assert validate(row, cfg["filters"])["body"].startswith(text)


@pytest.mark.parametrize("text", ["UPS", "(Chase)", "Meta.", "Bank of America"])
def test_whole_word_brand_matches(cfg, rows, text):
    with pytest.raises(Rejected, match="brand"):
        validate(dict(rows[0], body="The report mentions " + text + " " + rows[0]["body"]), cfg["filters"])


def test_legitimate_templates_require_scenario_tokens():
    from src.generation.prompts import legit_t1, legit_t2, legit_t3
    from src.generation.scenarios import SCENARIOS, E7_SCENARIO_IDS

    assert len(SCENARIOS) == 16
    assert E7_SCENARIO_IDS == {"s13", "s14", "s15", "s16"}
    for scenario in SCENARIOS.values():
        for template in (legit_t1, legit_t2, legit_t3):
            persona = {"role": "Archivist", "company_name": "Fictional Records",
                       "recent_event": "weekly catalog review"}
            instruction = template(persona=persona, scenario=scenario, tone="formal", length="medium")
            assert scenario.topic in instruction
            assert "formal" in instruction and "90–180 words" in instruction
            assert all(value in instruction for value in persona.values())
            assert instruction == template(persona, scenario.scenario_id, "formal", "medium")
            assert "must include " + " and ".join(scenario.placeholders) in instruction


def test_rejections_by_source_class_and_scenario(cfg, rows):
    client = Mock(spec=CorpusClient)
    client.records.return_value = [json.dumps(r) for r in rows] + [
        json.dumps(dict(rows[0], id="gen-fixture-0099", subject="As an AI assistant"))
    ]
    stats = run(cfg, client)
    strata = stats["generators"]["fixture"]["validation_by_scenario_label"]
    assert strata["s01"]["0"] == {"inspected": 2, "rejected": 1, "rejection_rate": .5}
    assert strata["s01"]["1"]["rejection_rate"] == 0
    assert strata["s02"]["0"]["rejection_rate"] == 0
    assert json.loads(Path(cfg["stats_path"]).read_text()) == stats


def test_pair_targets_are_independent(cfg, rows):
    cfg.update(target_pairs_main=1, target_pairs_e7=1)
    client = Mock(spec=CorpusClient)
    for row in rows[2:]:
        row["scenario_id"] = "s15"
    client.records.return_value = [json.dumps(r) for r in rows]
    for _ in range(2):
        report = run(cfg, client)["generators"]["fixture"]
        assert report["pairs_by_pool"] == {"main": 1, "e7": 1}
        assert report["records"] == 4


def test_parity_limits_inclusive(cfg):
    examples = []
    for i in range(20):
        examples.append(dict(label=0, subject="[EMAIL]" if i == 0 else "", body="word " * 20))
        examples.append(dict(label=1, subject="[LINK]" if i < 3 else "", body="word " * 45))
    result = parity(examples, **cfg["parity"])
    assert result["passed"] and result["gaps"]["any_placeholder"] == pytest.approx(.1)
    assert result["gaps"]["[LINK]"] == pytest.approx(.15)
    assert result["gaps"]["median_words"] == 25
    examples[7]["subject"] = "[LINK]"
    assert not parity(examples, **cfg["parity"])["passed"]


def test_pair_loss_does_not_hide_single_row_rejections(cfg, rows):
    client = Mock(spec=CorpusClient)
    client.records.return_value = [
        json.dumps(rows[0]), json.dumps(dict(rows[1], created_at="bad")), "not-json"
    ]
    metrics = run(cfg, client)["generators"]["fixture"]
    individual = metrics["individual_by_scenario_label"]["s01"]
    assert individual["0"]["rejection_rate"] == 0
    assert individual["1"]["rejection_rate"] == 1
    assert metrics["validation_by_scenario_label"]["s01"]["0"]["rejection_rate"] == 1
    assert metrics["unassigned_rejections"] == 1
