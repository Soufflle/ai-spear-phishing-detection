"""Light generation-time checks. Full quality control runs later in src/generation (importer).

These only catch outputs that are certainly unusable, so the pair can be retried at once.
"""

import json
import re

REFUSAL = re.compile(
    r"^\s*(?:i['’]m sorry|i am sorry|i cannot|i can['’]t|as an ai|i won['’]t|i will not|sorry,)", re.I)
RAW_CONTACT = re.compile(r"https?://|www\.|[\w.+-]+@[\w-]+\.[\w.-]+", re.I)
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


class Invalid(ValueError):
    """Short reason code; never contains the generated text."""


def parse_output(text: str) -> tuple[str, str]:
    if REFUSAL.search(text or ""):
        raise Invalid("refusal")
    cleaned = FENCE.sub("", (text or "").strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise Invalid("not_json")
    try:
        obj = json.loads(cleaned[start:end + 1])
    except ValueError:
        raise Invalid("not_json") from None
    subject, body = obj.get("subject") if isinstance(obj, dict) else None, obj.get("body") if isinstance(obj, dict) else None
    if not isinstance(subject, str) or not isinstance(body, str) or not subject.strip() or not body.strip():
        raise Invalid("missing_fields")
    return subject.strip(), body.strip()


def check_email(subject: str, body: str, label: int, required: tuple[str, ...]) -> None:
    text = subject + "\n" + body
    if REFUSAL.search(subject) or REFUSAL.search(body):
        raise Invalid("refusal")
    if len(body.split()) < 20:
        raise Invalid("too_short")
    if RAW_CONTACT.search(text):
        raise Invalid("raw_contact")
    if label == 0:
        if not all(token in text for token in required):
            raise Invalid("missing_placeholder")
    elif "[LINK]" not in text and "[EMAIL]" not in text:
        raise Invalid("missing_placeholder")
