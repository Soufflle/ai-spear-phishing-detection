"""Deterministic Jaccard joins with prefix filtering and transitive grouping."""

import hashlib
import math
import re
from collections import Counter, defaultdict

from .loaders import Email, EXTERNAL


class Clusters:
    def __init__(self, size):
        self.parents = list(range(size))

    def root(self, index):
        while index != self.parents[index]:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, left, right):
        a, b = self.root(left), self.root(right)
        self.parents[max(a, b)] = min(a, b)


def shingles(body: str, size: int) -> set[bytes]:
    words = re.findall(r"\w+", body.casefold())
    if not words:
        return {body.encode()}
    return {
        hashlib.blake2b(" ".join(words[i:i + size]).encode(), digest_size=12).digest()
        for i in range(max(1, len(words) - size + 1))
    }


def similar_pairs(bodies, shingle_size, threshold):
    """A qualifying pair must share a prefix token under any common total order."""
    postings = defaultdict(list)
    previous = []
    for i, body in enumerate(bodies):
        tokens = shingles(body, shingle_size)
        minimum = math.ceil(len(tokens) * threshold - 1e-10)
        prefix = sorted(tokens)[:len(tokens) - minimum + 1]
        candidates = {j for token in prefix for j in postings[token]}
        for j in candidates:
            other = previous[j]
            if len(other) < minimum or len(other) * threshold > len(tokens):
                continue
            common = len(tokens & other)
            if common / (len(tokens) + len(other) - common) >= threshold:
                yield i, j
        previous.append(tokens)
        for token in prefix:
            postings[token].append(i)


def deduplicate(emails: list[Email], shingle_size: int, threshold: float, cluster_cap: int,
                held_out_scenario_ids=()):
    if shingle_size < 1 or not 0 < threshold <= 1 or cluster_cap < 1:
        raise ValueError("Invalid deduplication settings")
    rows = sorted(emails, key=lambda row: (row.source in EXTERNAL, row.id))
    overlaps = set()
    content = Clusters(len(rows))
    leakage = Clusters(len(rows))
    prompts, exact, identifiers = {}, {}, {}
    unique = []
    core_exact = set()
    for i, row in enumerate(rows):
        digest = hashlib.sha256(f"{row.subject}\n{row.body}".encode()).digest()
        if identifiers.setdefault(row.id, digest) != digest:
            raise ValueError("Conflicting IDs. Increase the corpus ID hash length.")
        if row.prompt:
            leakage.join(i, prompts.setdefault(row.prompt, i))
        pool = row.source if row.source in EXTERNAL else "core"
        if pool == "core":
            core_exact.add(digest)
        elif digest in core_exact:
            overlaps.add(i)
        first = exact.setdefault((pool, digest), i)
        if i == first:
            unique.append(i)
        else:
            content.join(i, first)
            leakage.join(i, first)

    for i, j in similar_pairs((rows[k].body for k in unique), shingle_size, threshold):
        a, b = unique[i], unique[j]
        if rows[a].source in EXTERNAL and rows[a].source != rows[b].source:
            if rows[b].source not in EXTERNAL:
                overlaps.add(a)
            continue
        content.join(unique[i], unique[j])
        leakage.join(unique[i], unique[j])

    # Discard ambiguous clusters rather than taking the first label seen.
    labels = defaultdict(set)
    for i, row in enumerate(rows):
        labels[content.root(i)].add(row.label)
    # Preserve test-only membership even if the held-out copy is dropped.
    reserved = {}
    for i, row in enumerate(rows):
        if row.prompt and row.prompt[1] in held_out_scenario_ids:
            reserved.setdefault(leakage.root(i), row.group_id)
    blocked = {content.root(i) for i in overlaps}
    counts = Counter()
    kept = []
    used = Counter()
    unique_indices = set(unique)
    for i, row in enumerate(rows):
        root = content.root(i)
        if root in blocked:
            counts[f"overlap_{row.source}"] += 1
        elif len(labels[root]) > 1:
            counts["conflicting_label"] += 1
        elif i not in unique_indices:
            counts["exact_duplicate"] += 1
        elif used[root] >= cluster_cap:
            counts["near_duplicate"] += 1
        else:
            used[root] += 1
            leader = rows[leakage.root(i)]
            # A duplicate may bridge several persona/scenario pairs. Use one
            # split key here but keep each row's own pair ID in the exported CSV.
            key = reserved.get(leakage.root(i), leader.group_id or leader.id)
            kept.append((row, key))
    return kept, counts
