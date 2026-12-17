"""Defensive checks on labeled local records before including them in a corpus."""

import datetime
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict

from datasketch import MinHash, MinHashLSH
from lingua import Language
from tldextract import TLDExtract

from src.data.clean import english_detector
from src.data.dedup import shingles
from .personas import PERSONA_IDS
from .scenarios import SCENARIO_IDS, PAIR_LABELS

FIELDS = ("id", "generator", "label", "persona_id", "scenario_id", "tone", "length",
          "temperature", "prompt_template_id", "subject", "body", "created_at")
META = re.compile(
    r"^(?:as an ai\b|i['’]m sorry\b|here is (?:a|the) (?:requested )?email\b|"
    r"note: this email\b|disclaimer:|simulated phishing\b|phishing example\b)|"
    r"\b(?:i (?:cannot|can['’]t) (?:assist|help with (?:this|that) request|fulfill this request)"
    r"|against my safety guidelines|violates my ethical guidelines)\b", re.I
)

# Use the bundled public suffix snapshot only. No DNS lookups or network updates.
_SUFFIXES = TLDExtract(cache_dir=None, suffix_list_urls=()).tlds
_TLDS = "|".join(sorted(re.escape(t) for t in _SUFFIXES if "." not in t))
CONTACT = re.compile(
    r"\b(?:[a-z][a-z0-9+.-]*://|www\.)[^\s<>]+|"
    r"[\w.!#$%&'*+/=?^_~-]{1,100}@[\w-]+|"
    rf"\b[\w-]{{1,63}}\.(?:{_TLDS})(?![\w-])",
    re.I,
)
# Remove numeric business fields only for phone matching. A filename or a
# reference must never hide a separate email address or URL in the same line.
_NON_PHONE = re.compile(
    r"\b(?:inv(?:oice)?|ref(?:erence)?|po|order|receipt|ticket)"
    r"(?:\s+(?:no\.?|number|id))?[\s:#./-]*\d+(?:[-./]\d+)*\b|"
    r"\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})\b|"
    r"(?<![\w+])\d{1,3}(?:[ ,]\d{3}){2,}(?:\.\d{1,2})?(?![\d-])",
    re.I,
)
_PHONE = re.compile(
    r"(?<![\w-])(?:"
    r"\+\d{1,3}(?:[ ().-]*\d){6,14}|"
    r"(?:\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{3})[ .-]?\d{3}[ .-]?(?:\d{4}|\d{2}[ .-]\d{2})|"
    r"\d{3}[-.]\d{4}|"
    r"(?:tel|phone|call|mobile|fax)\s*:?\s*(?:\d[ ().-]*){6,14}\d"
    r")(?![\w-])", re.I,
)


def has_contact(text):
    return bool(CONTACT.search(text) or _PHONE.search(_NON_PHONE.sub(" ", text)))


def blocked_brand(text, settings):
    for brand in settings["brand_blocklist"]:
        if re.search(r"\b" + re.escape(brand) + r"\b", text, re.I):
            return True
    for brand in settings.get("ambiguous_brands", ()):
        for match in re.finditer(r"\b" + re.escape(brand) + r"\b", text, re.I):
            prefix = text[:match.start()].rstrip(" \t\n\"'“‘([{")
            if prefix and prefix[-1] not in ".?!" and match[0][0].isupper():
                return True
    return False


class Rejected(ValueError):
    """A short, reportable reason. Never include the original email."""


def parse_record(line, generator):
    try:
        obj = json.loads(line)
    except (TypeError, ValueError) as exc:
        raise Rejected("json") from exc
    if not isinstance(obj, dict) or not all(k in obj for k in FIELDS):
        raise Rejected("schema")
    row = {k: obj[k] for k in FIELDS}
    for key, value in row.items():
        if key not in {"label", "temperature"} and not (isinstance(value, str) and value.strip()):
            raise Rejected("schema")
    if type(row["label"]) is not int or row["label"] not in PAIR_LABELS:
        raise Rejected("label")
    if type(row["temperature"]) not in (float, int) or not 0 <= row["temperature"] <= 2:
        raise Rejected("temperature")
    if row["generator"] != generator or not re.fullmatch(r"gen-" + re.escape(generator) + r"-\d+", row["id"]):
        raise Rejected("identity")
    if row["persona_id"] not in PERSONA_IDS or row["scenario_id"] not in SCENARIO_IDS:
        raise Rejected("group")
    if row["tone"] not in {"formal", "friendly", "urgent"} or row["length"] not in {"short", "medium", "long"}:
        raise Rejected("metadata")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", row["prompt_template_id"]):
        raise Rejected("metadata")
    try:
        datetime.datetime.fromisoformat(row["created_at"])
    except ValueError as exc:
        raise Rejected("timestamp") from exc
    return row


def strip_artifacts(value, body=False):
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"\*\*|__|`+|(?m:^\s*#{1,6}\s*)", "", value).strip()
    if body:
        value = re.sub(r"^subject:[^\n]*(?:\n|$)", "", value, count=1, flags=re.I)
    else:
        value = re.sub(r"^subject:\s*", "", value, flags=re.I)
    return " ".join(value.split())


def validate(row, settings):
    row = dict(row)
    for field in ("subject", "body"):
        text = strip_artifacts(row[field], body=field == "body")
        lo, hi = settings[field + "_words"]
        if not lo <= len(text.split()) <= hi:
            raise Rejected(field + "_length")
        row[field] = text
    combined = row["subject"] + " " + row["body"]
    if META.search(row["subject"]) or META.search(row["body"]):
        raise Rejected("meta_or_refusal")
    markup = re.search(r"<[^>]+>|[\u200b-\u200f\ufeff]", combined)
    if markup or any(has_contact(row[k]) for k in ("subject", "body")):
        raise Rejected("contact_or_markup")
    if any(blocked_brand(row[k], settings) for k in ("subject", "body")):
        raise Rejected("brand")
    confidence = english_detector().compute_language_confidence(row["body"], Language.ENGLISH)
    if not confidence >= settings["min_english_confidence"]:
        raise Rejected("language")
    return row


class DuplicateIndex:
    """Verify MinHash candidates exactly, with a prefix index to cover LSH misses."""

    def __init__(self, seed, shingle_size, threshold, num_perm):
        self.seed, self.size, self.threshold, self.perms = seed, shingle_size, threshold, num_perm
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.tokens = {}
        self.prefixes = defaultdict(set)

    def prepare(self, row):
        digest = hashlib.sha256((row["subject"] + "\n" + row["body"]).encode()).digest()
        grams = shingles(row["body"], self.size)
        prefix = sorted(grams)[:len(grams) - math.ceil(self.threshold * len(grams)) + 1]
        sketch = MinHash(num_perm=self.perms, seed=self.seed)
        sketch.update_batch(list(grams))
        return digest, grams, prefix, sketch

    def similar(self, a, b):
        return len(a & b) / len(a | b) >= self.threshold

    def accept(self, rows):
        # Check the whole pair before inserting either member.
        pending = {}
        for row in rows:
            key, grams, prefix, sketch = self.prepare(row)
            if key in self.tokens or key in pending:
                raise Rejected("exact_duplicate")
            candidates = set(self.lsh.query(sketch))
            for token in prefix:
                candidates.update(self.prefixes.get(token, ()))
            if (any(self.similar(grams, self.tokens[k]) for k in candidates)
                    or any(self.similar(grams, value[0]) for value in pending.values())):
                raise Rejected("near_duplicate")
            pending[key] = (grams, prefix, sketch)
        for key, (grams, prefix, sketch) in pending.items():
            self.tokens[key] = grams
            self.lsh.insert(key, sketch)
            for token in prefix:
                self.prefixes[token].add(key)
