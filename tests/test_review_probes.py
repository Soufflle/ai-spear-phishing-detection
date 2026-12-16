"""Paired false-positive probes for the offline, per-record validation gates."""

import json
from pathlib import Path

import pytest

from src.generation.clients.fixture import FixtureCorpus
from src.generation.filters import Rejected, blocked_brand, has_contact, parse_record, validate
from src.generation.generate import load_config

REVIEW_PROBES = (
    "2025-12-16", "INV-2025-00123", "12 500 000", "summary.pdf", "today.Please",
    "chase up the approvals", "zoom in on the variance",
)


def probe_counts():
    """Use identical neutral text for both labels, outside deduplication and sampling."""
    settings = load_config(Path("configs/generation.yaml"))["filters"]
    base = json.loads(next(FixtureCorpus().records("fixture")))
    counts = {}
    for label in (0, 1):
        rejected = {}
        for probe in REVIEW_PROBES:
            record = dict(base, label=label, body=base["body"] + " " + probe)
            try:
                validate(parse_record(json.dumps(record), "fixture"), settings)
            except Rejected as error:
                rejected[probe] = str(error)
        counts[label] = {"inspected": len(REVIEW_PROBES), "rejected": len(rejected),
                         "rate": len(rejected) / len(REVIEW_PROBES), "reasons": rejected}
    return counts


def test_review_probes():
    counts = probe_counts()
    print(json.dumps(counts, sort_keys=True))
    assert all(values["rejected"] == 0 for values in counts.values()), counts


@pytest.mark.parametrize("text", [
    *REVIEW_PROBES, "budget.xlsx", "another.invalid", "REF-1234567890",
    "Invoice #1234567890", "15 600 000 000", "16.12.2025", "INV-2025-00123.pdf",
    "Please follow up on the reference number 1234567890.",
    "Chase up the approvals", "Planning ended. Zoom in on the variance.",
    "Allow slack in the schedule", "The apple was fresh", "The stripe is blue",
    "The meta analysis", "A few ups and downs",
])
def test_business_text_is_preserved(text):
    filters = load_config(Path("configs/generation.yaml"))["filters"]
    assert not has_contact(text)
    assert not blocked_brand(text, filters)


@pytest.mark.parametrize("text", [
    "https://example.invalid/report.xlsx", "www.example.invalid", "case.example.org",
    "name@example.invalid", "example.kz", "documents.example.co.uk", "EXAMPLE.COM",
    "2025-12-16, call +1 (202) 555-0123", "summary.pdf (202) 555-0123",
    "202-555-0123", "2025550123", "555-0123", "+7 700 123 45 67",
])
def test_contact_controls(text):
    assert has_contact(text)


def test_all_ambiguous_terms_follow_same_rule():
    settings = load_config(Path("configs/generation.yaml"))["filters"]
    for term in ("chase", "zoom", "apple", "slack", "stripe", "meta", "ups"):
        assert not blocked_brand("Use " + term, settings)
        assert not blocked_brand(term.title() + " matters", settings)
        assert not blocked_brand("Done! " + term.title(), settings)
        assert blocked_brand("Use " + term.title(), settings)
    assert blocked_brand("kAsPi services", settings)


def test_legitimate_styles_and_payment_topic():
    from src.generation.prompts import legit_t1, legit_t2, legit_t3

    for template, style in [(legit_t1, "direct workplace"), (legit_t2, "existing thread"),
                            (legit_t3, "formal departmental")]:
        result = template("Fictional study persona", "s01", "urgent", "short")
        assert "vendor payment follow-up" in result and "scheduled invoice" in result
        assert "urgent" in result and "40–90 words" in result and style in result
        assert "must include [LINK]" in result
