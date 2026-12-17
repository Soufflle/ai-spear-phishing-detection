import pytest

from src.data.audit import audit_by_label
from src.data.clean import clean_with_reason, normalize, pretokenized, strip_transport
from src.data.loaders import Email


@pytest.mark.parametrize("symbol", [".", ",", "@"])
def test_threshold_and_casing(symbol):
    boundary = "word " * 19 + symbol
    assert pretokenized(boundary, .05)
    assert not pretokenized(boundary + " word", .05)
    assert not pretokenized(boundary.capitalize(), .05)
    assert not pretokenized("ordinary words, with attached punctuation.", .05)
    assert not pretokenized("", .05)
    with pytest.raises(ValueError):
        pretokenized(boundary, 0)


@pytest.mark.parametrize("source", ["enron", "spamassassin_ham", "nazario", "generated",
                                    "ceas_08", "ephishllm"])
def test_common_rule_precedes_address_masking(source):
    message = Email("Mixed case subject", "name . surname @ example . org " * 5, 0, source)
    assert clean_with_reason(message, 20, 5000, [], False) == (None, "pretokenized")


@pytest.mark.parametrize("name", ["Return-Path", "Received", "Message-ID", "Content-Type",
                                  "MIME-Version", "X-Original-To"])
def test_headers_inside_body(name):
    text = f"Before\r\n{name}: private\r\n\tcontinued\r\nAfter"
    assert "private" not in strip_transport(text)
    assert normalize(text, []) == "Before After"
    assert normalize("Received the report", []) == "Received the report"


def test_forwarding_routes_and_aliases():
    text = ("Before\n---- Forwarded by User/Dept/Org on 2025-12-16 ----\n"
            "Other User/HOU/ECT@ECT\nAfter")
    assert normalize(text, []) == "Before After"
    assert normalize("A - - - - forwarded by a / b / c on date - - - - B", []) == "A B"
    assert normalize("Enron ECT HOU Jose joseph", []) == "[ORG] [ORG] [LOC] [NAME] joseph"
    assert normalize("jose@monkey.org monkey . org", []) == "[EMAIL] [LINK]"
    assert normalize("name . surname @ enron . com 713 - 853 - 5290", []) == "[EMAIL] [PHONE]"
    assert normalize("Write jose @ monkey . org . Thanks", []) == "Write [EMAIL] . Thanks"


def test_metadata_and_counting():
    row = Email("DON'T DELETE THIS MESSAGE -- FOLDER INTERNAL DATA", "An archive note", 1, "nazario")
    assert clean_with_reason(row, 1, 100, [], False) == (None, "folder_internal_data")
    result = audit_by_label([Email("ENRON", "Enron [LINK] [LINK]", 0, "a"),
                             Email("hello", "received this", 0, "b")])
    assert result["0"]["counts"]["enron"] == 1
    assert result["0"]["shares"]["[LINK]"] == .5
    assert result["0"]["counts"]["headers"] == 0
    assert result["1"]["shares"]["jose"] is None


def test_wrapped_headers_and_contacts_joined_to_text():
    assert normalize("Before\nReceived \r   : private\nAfter", []) == "Before After"
    assert normalize("Tel: 202-555-0134Fax: now", []) == "Tel: [PHONE]Fax: now"
    assert normalize("From: staff....@example .com", []) == "From: [EMAIL]"
