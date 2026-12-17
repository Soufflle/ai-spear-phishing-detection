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


TRANSPORT = re.compile(
    r"(?im)^[ \t>]*(?:return-path|received|message-id|content-type|mime-version|x-[\w-]+)"
    r"[ \t]*:[^\n]*(?:\n[ \t]+[^\n]*)*"
)
INLINE_HEADER = re.compile(
    r"(?im)\b(?:return-path|received|message-id|content-type|mime-version|x-[\w-]+)\s*:[^\n]*"
)
FORWARD_BANNER = re.compile(
    r"(?is)(?:-\s*){3,}\bforwarded\s+by\b.{0,400}?(?:-\s*){3,}"
)
ROUTING = re.compile(
    r"(?im)(?:^[ \t]*(?:[\w.'-]+[ \t]+){0,3}|(?<![\w/]))[\w.'-]+"
    r"(?:\s*/\s*[a-z][\w.-]*){2,5}\s*@\s*[a-z][\w-]*(?![\w.-])"
)
SPACED_ADDRESS = re.compile(
    r"(?i)\b[\w+-]+(?:\s*\.\s*[\w+-]+){0,5}\s*@\s*"
    r"[\w-]+(?:\s*\.\s*[\w-]+){0,4}?\s*\.\s*"
    r"(?:(?:com|net|org|edu|gov|io|co\s*\.\s*uk|[a-z]{2})\b|[a-z]{2,20}\b(?!\s*\.\s*[a-z]{2,3}\b))"
)
BROKEN_ADDRESS = re.compile(
    r"(?i)[\w.+-]{1,100}\s*@\s*[\w-]+\s*\.\s*[a-z][a-z0-9-]{1,62}\b"
)
SPACED_PHONE = re.compile(
    r"(?<!\d)(?:(?:\+\d{1,3}|1)\s*[-. ]\s*)?(?:\(\s*)?\d{3}\s*\)?\s*[-.]\s*\d{3}\s*[-.]\s*\d{4}(?!\d)"
)
INTERNAL = re.compile(r"(?i)\bfolder\s+internal\s+data\b")
IDENTITIES = re.compile(r"(?i)\b(?:enron|ect|hou|jos[eé])\b")
MASK = {"enron": "[ORG]", "ect": "[ORG]", "hou": "[LOC]", "jose": "[NAME]", "josé": "[NAME]"}


def pretokenized(text: str, threshold: float) -> bool:
    """Check the unmasked body before upper-case placeholders can hide its casing."""
    if not 0 < threshold <= 1:
        raise ValueError("pretokenized_share must be in (0, 1]")
    if any(c.isupper() for c in text):
        return False
    tokens = text.split()
    return bool(tokens) and sum(t in {".", ",", "@"} for t in tokens) / len(tokens) >= threshold


def strip_transport(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if ":" in text:
        text = INLINE_HEADER.sub("", TRANSPORT.sub("", text))
    if "forwarded" in text.casefold():
        text = FORWARD_BANNER.sub(" ", text)
        text = re.sub(r"(?im)^[ \t-]*forwarded[ \t]+by\b[^\n]*", "", text)
    return text


def normalize(text: str, legacy_terms: list[str]) -> str:
    text = strip_transport(text)
    if "@" in text and "/" in text:
        text = ROUTING.sub(" ", text)
    text = " ".join(text.replace("**", "").replace("__", "").replace("`", "").split())
    if "forwarded" in text.casefold():
        text = re.sub(r"(?i)\bforwarded\s+by\b", " ", text)
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1 [LINK]", text)
    if "@" in text:
        text = SPACED_ADDRESS.sub("[EMAIL]", ADDRESS.sub("[EMAIL]", text))
        if "@" in text:
            text = BROKEN_ADDRESS.sub("[EMAIL]", text)
    text = re.sub(r"(?i)\bmonkey\s*\.\s*org\b", "monkey.org", text)
    text = URL.sub("[LINK]", text)
    text = PHONE.sub("[PHONE]", DATE.sub("[DATE]", SPACED_PHONE.sub("[PHONE]", text)))
    text = IDENTITIES.sub(lambda m: MASK[m[0].casefold()], text)
    for term in legacy_terms:
        text = re.sub(rf"\b{re.escape(term)}\b", "[SYSTEM]", text, flags=re.I)
    return " ".join(text.split())


@lru_cache(maxsize=1)
def english_detector():
    return LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()


def clean_with_reason(email: Email, min_words: int, max_words: int, legacy_terms: list[str],
                      english_only: bool, pretokenized_share: float = 0.05):
    subject = plain_text(email.subject)
    raw_body = plain_text(email.body)
    if INTERNAL.search(subject) or INTERNAL.match(raw_body.lstrip()):
        return None, "folder_internal_data"
    if pretokenized(raw_body, pretokenized_share):
        return None, "pretokenized"
    lines = []
    for raw in strip_transport(raw_body).splitlines():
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
    body = normalize("\n".join(lines), legacy_terms)
    if not body or not min_words <= len(body.split()) <= max_words:
        return None, "length"
    if english_only and email.source != "ephishllm":
        if english_detector().detect_language_of(body) != Language.ENGLISH:
            return None, "language"
    subject = normalize(re.sub(r"(?i)^subject:\s*", "", subject.strip()), legacy_terms)
    digest = hashlib.sha256(f"{subject}\n{body}".encode()).hexdigest()
    return replace(email, subject=subject, body=body, id=email.id or f"{email.source}-{digest[:8]}"), None


def clean(email: Email, min_words: int, max_words: int, legacy_terms: list[str],
          english_only: bool, pretokenized_share: float = 0.05) -> Email | None:
    return clean_with_reason(email, min_words, max_words, legacy_terms, english_only, pretokenized_share)[0]
