from collections import Counter
from dataclasses import replace

import pytest

from src.data.clean import clean, normalize, plain_text
from src.data.dedup import deduplicate, shingles, similar_pairs
from src.data.loaders import Email
from src.data.split import balance, group_name, split_groups

RATIOS = {"train": .7, "val": .15, "test": .15}


def test_html_placeholders_and_artifacts():
    text = "<head>ignore</head><p>Ｏne &amp; two</p><blockquote>old</blockquote><script>code</script>"
    assert plain_text(text).strip() == "One & two"
    assert normalize("x@example.invalid https://example.invalid 2024 +1 202 555 0134", []) == (
        "[EMAIL] [LINK] [DATE] [PHONE]"
    )
    assert normalize("123  555    9876 and **www.example.invalid**", []) == "[PHONE] and [LINK]"
    assert normalize("Lotus Notes", ["Lotus Notes"]) == "[SYSTEM]"
    row = Email("", "Here is the email:\n**Subject:** Status\nFrom: test\n"
                    "Project notes <<link>>\n> old\n-- \nName", 0, "enron")
    result = clean(row, 3, 3, [], False)
    assert result.subject == "Status"
    assert result.body == "Project notes [LINK]"
    assert clean(row, 4, 40, [], False) is None
    assert clean(row, 1, 2, [], False) is None
    assert clean(replace(row, body="  "), 0, 30, [], False) is None
    assert clean(row, 3, 3, [], False).id == result.id
    assert clean(replace(row, body="Мы обсуждали планы на летние каникулы в нашей школе."),
                 2, 40, [], True) is None


def test_prefix_join_matches_brute_force():
    texts = [" ".join(f"term{x}" for x in range(i, i + n))
             for n in (5, 10, 25, 40, 50) for i in range(7)]
    tokens = [shingles(t, 5) for t in texts]
    expected = {(i, j) for i, a in enumerate(tokens) for j, b in enumerate(tokens[:i])
                if len(a & b) / len(a | b) >= .8}
    assert set(similar_pairs(texts, 5, .8)) == expected
    assert set(similar_pairs(["a b c d e", "a b c d"], 1, .8)) == {(1, 0)}


def test_transitive_duplicates_and_prompt_bridge():
    base = Email("title", " ".join(f"item{i}" for i in range(50)), 0, "generated",
                 "m", "a", ("person", "one"))
    copy = replace(base, id="b", prompt=("person", "two"))
    near = replace(copy, id="c", body=base.body + " end", subject="other")
    twin = replace(copy, id="d", label=1, body="different topic")
    kept, drops = deduplicate([base, copy, near, twin], 5, .8, 1)
    assert [r.id for r, _ in kept] == ["a", "d"]
    assert kept[0][1] == kept[1][1]
    assert drops == {"exact_duplicate": 1, "near_duplicate": 1}
    conflict = replace(copy, label=1)
    assert deduplicate([base, conflict], 5, .8, 1)[1]["conflicting_label"] == 2


def test_external_overlap_does_not_change_core():
    row = Email("", " ".join(f"item{i}" for i in range(50)), 0, "enron", id="z")
    benchmark = replace(row, source="ceas_08", label=1, id="a", body=row.body + " end")
    kept, drops = deduplicate([row, benchmark], 5, .8, 1)
    assert kept == [(row, "z")] and drops["overlap_ceas_08"] == 1


def test_split_balance_and_seed():
    rows = [(Email("", "sample", label, "generated", gen, f"{gen}-{label}-{i}"), str(i))
            for i in range(20) for label in (0, 1) for gen in ("a", "b")]
    assignment = split_groups(rows, RATIOS, 42)
    assert assignment == split_groups(rows[::-1], RATIOS, 42)
    assert assignment != split_groups(rows, RATIOS, 43)
    assert Counter(assignment.values()) == {"train": 14, "val": 3, "test": 3}
    assert group_name(1, "b") == "phishing_ai"
    assert group_name(0, "human") == "legit_human"
    sampled = balance(rows, {"human": 20, "ai": 10}, 42)
    assert Counter((r.generator, r.label) for r, _ in sampled) == {
        ("a", 0): 5, ("a", 1): 5, ("b", 0): 5, ("b", 1): 5,
    }
    with pytest.raises(ValueError):
        split_groups(rows, {"train": 1}, 42)


def test_cluster_cap_and_transitive_matches():
    # Consecutive rows overlap at 9/11, endpoints overlap at 8/12.
    rows = [
        Email("", " ".join(f"w{k}" for k in range(i, i + 10)), 0, "enron", id=str(i))
        for i in range(3)
    ]
    kept, drops = deduplicate(rows, 1, .8, 2)
    assert len(kept) == 2 and len({group for _, group in kept}) == 1
    assert drops["near_duplicate"] == 1
    with pytest.raises(ValueError, match="Conflicting IDs"):
        deduplicate([rows[0], replace(rows[1], id="0")], 1, .8, 1)


def test_rare_source_and_missing_label():
    rows = [
        (Email("", "note", int(i >= 20), source, id=str(i)), str(i))
        for i, source in enumerate(["enron"] * 18 + ["spamassassin_ham"] * 2 + ["nazario"] * 10)
    ]
    limits = {"human": 6000, "ai": 3000}
    result = balance(rows, limits, 42)
    assert Counter(r.source for r, _ in result) == {
        "enron": 9, "spamassassin_ham": 1, "nazario": 10
    }
    with pytest.raises(ValueError, match="Both labels"):
        balance(rows[:20], limits, 42)


def test_human_count_follows_phishing_up_to_cap():
    rows = [(Email("", "sample", label, "nazario" if label else "enron", id=f"{label}-{i}"), str(i))
            for label in (0, 1) for i in range(6001)]
    limits = {"human": 6000, "ai": 3000}
    result = balance(rows, limits, 42)
    assert Counter(r.label for r, _ in result) == {0: 6000, 1: 6000}
    with pytest.raises(ValueError, match="Need 6000 legitimate human emails"):
        balance(rows[2:], limits, 42)


def test_held_out_scenario_overrides_even_when_duplicate_is_removed():
    base = Email("title", "sample text", 0, "generated", "a", "a", ("p01", "s01"))
    twin = replace(base, id="b", body="different example", label=1)
    duplicate = replace(base, id="z", prompt=("p02", "s14"))
    kept, _ = deduplicate([base, twin, duplicate], 5, .8, 1, held_out_scenario_ids=["s14"])
    assert len(kept) == 2
    assert set(split_groups(kept, RATIOS, 42).values()) == {"test"}
    assert split_groups([(base, "key")], RATIOS, 42, ["s01"]) == {"key": "test"}
    assert split_groups([(duplicate, "key")], RATIOS, 42, []) == {"key": "test"}
    with pytest.raises(ValueError, match="Unknown"):
        split_groups([], RATIOS, 42, ["s99"])
