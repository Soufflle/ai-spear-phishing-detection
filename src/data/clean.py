"""Apply the same text normalization to both labels and all generators."""

import hashlib
import html
import re
import unicodedata
from dataclasses import replace
from functools import lru_cache

from bs4 import BeautifulSoup
from lingua import Language, LanguageDetectorBuilder

from .loaders import Email

ADDRESS = re.compile(r"(?i)(?:mailto:)?[\w.!#$%&'*+/=?^_~|-]{1,100}@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(
    r"(?i)(?:(?:https?|ftp)://|www\.)[^\s<>()]+"
    r"|\b(?:[a-z0-9-]+\.)+(?:com|org|net|edu|gov|info|biz|io|[a-z]{2})\b(?:/[^\s<>()]*)?"
)
PHONE = re.compile(r"(?<!\w)\+?(?:\(?\d[(). -]? ?){8,14}\d(?!\w)")
DATE = re.compile(
    r"\b(?:\d{1,2}[./-]\d{1,2}[./-](?:\d{4}|\d{2})|"
    r"(?:19|20)\d\d(?:[./-]\d{1,2}[./-]\d{1,2})?)\b"
)
HTML = re.compile(r"(?i)</?[a-z][\w-]*(?:\s[^<>]*)?/?>")
STOP = re.compile(r"(?i)^(?:--|[- ]*original message[- ]*|on .+ wrote:)$")
HEADER = re.compile(r"(?i)^(?:from|to|cc|bcc|date|sent|reply-to|message-id|subject):\s*")
PREAMBLE = re.compile(r"(?i)^here(?: is|'s) (?:the |an? |your )?(?:requested )?email:?\s*$")


def plain_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\x00", " ")
    text = re.sub(r"(?i)<<\s*link\s*>>", "[LINK]", text)
    if not HTML.search(text):
        return html.unescape(text)
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup.select("script, style, head, blockquote, template, noscript"):
        tag.decompose()
    for tag in soup.find_all(["br", "div", "p", "li", "tr"]):
        tag.insert_before("\n")
        tag.insert_after("\n")
    return soup.get_text()


def normalize(text: str, legacy_terms: list[str]) -> str:
    text = " ".join(text.replace("**", "").replace("__", "").replace("`", "").split())
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1 [LINK]", text)
    if "@" in text:
        text = ADDRESS.sub("[EMAIL]", text)
    text = URL.sub("[LINK]", text)
    text = PHONE.sub("[PHONE]", DATE.sub("[DATE]", text))
    for term in legacy_terms:
        text = re.sub(rf"\b{re.escape(term)}\b", "[SYSTEM]", text, flags=re.I)
    return text


@lru_cache(maxsize=1)
def english_detector():
    return LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()


def clean(email: Email, min_words: int, max_words: int, legacy_terms: list[str],
          english_only: bool) -> Email | None:
    subject = plain_text(email.subject)
    lines = []
    for raw in plain_text(email.body).splitlines():
        line = raw.strip().replace("**", "").strip("`").strip()
        if not line or line.startswith(">"):
            continue
        if STOP.match(line):
            break
        if not lines:
            if PREAMBLE.match(line):
                continue
            if HEADER.match(line):
                if not subject and line.lower().startswith("subject:"):
                    subject = line.partition(":")[2]
                continue
        lines.append(line)
    body = normalize(" ".join(lines), legacy_terms)
    if not body or not min_words <= len(body.split()) <= max_words:
        return None
    if english_only and email.source != "ephishllm":
        if english_detector().detect_language_of(body) != Language.ENGLISH:
            return None
    subject = normalize(re.sub(r"(?i)^subject:\s*", "", subject.strip()), legacy_terms)
    digest = hashlib.sha256(f"{subject}\n{body}".encode()).hexdigest()
    return replace(email, subject=subject, body=body, id=email.id or f"{email.source}-{digest[:8]}")
