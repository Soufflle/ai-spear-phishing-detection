"""Read only the preferred text body. Do not extract attachments."""

import mailbox
from email import policy
from email.parser import BytesParser
from pathlib import Path

from .record import Email


def parse_message(raw: bytes, label: int, source: str) -> Email:
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    part = msg.get_body(preferencelist=("plain", "html"))
    body = ""
    if part is not None:
        try:
            body = part.get_content()
        except (LookupError, UnicodeError):
            body = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
    return Email(str(msg.get("Subject", "")), body, label, source)


def phishing_mbox(path: Path, source: str):
    box = mailbox.mbox(str(path), create=False)
    try:
        for key in box.iterkeys():
            yield parse_message(box.get_bytes(key), 1, source)
    finally:
        box.close()
