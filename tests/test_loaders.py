import json
from email.message import EmailMessage

import pytest

from src.data.loaders import generated_jsonl, load_sources
from src.data.loaders.champa_csv import champa_csv
from src.data.loaders.ephishllm import ephishllm
from src.data.loaders.nazario_mbox import parse_message, nazario_mbox


@pytest.mark.parametrize("source,labels", [
    ("enron", [0]), ("spamassassin_ham", [0]), ("nazario", [1]), ("ceas_08", [0, 1]),
])
def test_csv_filters(tmp_path, source, labels):
    path = tmp_path / "records.csv"
    path.write_text('subject,body,label\n,"multi\nline",0\nA,B,1\n', encoding="utf-8-sig")
    assert [r.label for r in champa_csv(path, source)] == labels
    path.write_text("subject,label\ns,0\n")
    with pytest.raises(ValueError, match="header"):
        list(champa_csv(path, source))


def test_mime_and_mbox(tmp_path):
    message = EmailMessage()
    message["Subject"] = "Résumé"
    message["From"] = "sender@example.invalid"
    message.set_content("Meeting minutes")
    message.add_alternative("<p>Other version</p>", subtype="html")
    message.add_attachment("Private attachment", filename="note.txt")
    raw = message.as_bytes()
    row = parse_message(raw, 1, "nazario")
    assert row.subject == "Résumé" and row.body.strip() == "Meeting minutes"
    path = tmp_path / "archive"
    path.write_bytes(b"From local Sat Jan  1 00:00:00 2022\n" + raw)
    assert list(nazario_mbox(path, "nazario")) == [row]


def test_ephishllm(tmp_path):
    path = tmp_path / "test.json"
    path.write_text(json.dumps([
        {"Language": lang, "type": 0, "Subject": "", "Body": "Note"}
        for lang in ("en", "English", "it")
    ]))
    records = list(ephishllm(path, "ephishllm"))
    assert [r.generator for r in records] == ["ephishllm"] * 2


def test_generated_schema_and_ids(tmp_path):
    path = tmp_path / "samples.jsonl"
    record = dict(id="gen-a-2", generator="a", persona_id="p01", scenario_id="s01",
                  label=1, subject="Note", body="Test sample")
    path.write_text((json.dumps(record) + "\n") * 2)
    assert next(generated_jsonl(path, "generated")).prompt == ("p01", "s01")
    with pytest.raises(ValueError, match="Duplicate"):
        list(load_sources([dict(name="generated", format="generated_jsonl", paths=[path])]))
    path.write_text(json.dumps(dict(record, label=True)))
    with pytest.raises(ValueError, match=":1"):
        list(generated_jsonl(path, "generated"))
    with pytest.raises(FileNotFoundError):
        list(load_sources([dict(name="enron", format="champa_csv", paths=[tmp_path / "missing"])]))
