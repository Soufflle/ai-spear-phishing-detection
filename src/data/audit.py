"""Count marker prevalence per exported label without recording private text."""

import re
from collections import Counter

MARKERS = {
    **{word: re.compile(rf"\b{word}\b", re.I) for word in ("enron", "ect", "hou", "jose")},
    "forwarded_by": re.compile(r"\bforwarded\s+by\b", re.I),
    "monkey_org": re.compile(r"\bmonkey\s*\.\s*org\b", re.I),
    "headers": re.compile(
        r"\b(?:return-path|received|message-id|content-type|mime-version|x-[\w-]+)\s*:", re.I
    ),
    "spaced_address": re.compile(r"[\w.-]+\s+@\s+[\w-]+\s*\.\s*[a-z]{2,}", re.I),
    "spaced_phone": re.compile(r"\b\d{3}\s+-\s+\d{3}\s+-\s+\d{4}\b"),
    "address_pattern": re.compile(r"\b[\w.-]+\s*@\s*[\w-]+\s*\.\s*[a-z]{2,}", re.I),
    "phone_pattern": re.compile(r"\d{3}\s*-\s*\d{3}\s*-\s*\d{4}"),
    "[LINK]": re.compile(r"\[LINK\]"),
    "[EMAIL]": re.compile(r"\[EMAIL\]"),
}


def audit_by_label(rows):
    """Use the number of rows containing each marker, not occurrence counts."""
    counts = {"0": Counter(), "1": Counter()}
    for row in rows:
        values = counts[str(row.label)]
        text = row.subject + "\n" + row.body
        values["rows"] += 1
        values.update(name for name, pattern in MARKERS.items() if pattern.search(text))

    result = {}
    for label, values in counts.items():
        n = values["rows"]
        result[label] = {
            "rows": n,
            "counts": {key: values[key] for key in MARKERS},
            "shares": {key: values[key] / n if n else None for key in MARKERS},
        }
    return result
