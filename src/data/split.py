"""Assign whole leakage groups to splits, balancing each label and generator."""

import math
import random
from collections import Counter, defaultdict


def group_name(label, generator):
    return ("phishing" if label else "legit") + ("_human" if generator == "human" else "_ai")


def split_groups(rows, ratios, seed):
    if (set(ratios) != {"train", "val", "test"} or min(ratios.values()) <= 0
            or not math.isclose(sum(ratios.values()), 1.0)):
        raise ValueError("Expected positive train, val and test ratios summing to one")
    groups = defaultdict(Counter)
    totals = Counter()
    for row, group in rows:
        key = (row.label, row.generator)
        groups[group][key] += 1
        totals[key] += 1

    # Seeded tie breaking makes the split independent of input file order.
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda group: -groups[group].total())
    assigned = {}
    actual = {split: Counter() for split in ratios}
    for group in order:
        sizes = groups[group]

        def cost(split):
            # Change in squared error, scaled to give rare strata a voice.
            return sum(
                size * (2 * (actual[split][key] - ratios[split] * totals[key]) + size)
                / totals[key]
                for key, size in sizes.items()
            )

        split = min(ratios, key=cost)
        assigned[group] = split
        actual[split].update(sizes)
    return assigned


def balance(rows, max_per_class, seed):
    """Sample after deduplication, preserving each label's source/model mix."""
    rng = random.Random(seed)
    pools = defaultdict(list)
    for row, group in rows:
        pools[row.generator == "human", row.label].append((row, group))
    selected = []
    for human, limit in ((True, max_per_class["human"]), (False, max_per_class["ai"])):
        sizes = [len(pools[human, label]) for label in (0, 1)]
        if max(sizes) and not min(sizes):
            raise ValueError("Both labels are required in each active slice")
        target = min(limit, sizes[1]) if human else min(limit, *sizes)
        if sizes[0] < target:
            raise ValueError(f"Need {target} legitimate human emails, found {sizes[0]}")
        for label in (0, 1):
            strata = defaultdict(list)
            for row, group in pools[human, label]:
                strata[row.source if human else row.generator].append((row, group))
            remaining = target
            total = sizes[label]
            for name in sorted(strata):
                pool = strata[name]
                count = round(remaining * len(pool) / total)
                selected.extend(rng.sample(pool, count))
                remaining -= count
                total -= len(pool)
    return sorted(selected, key=lambda pair: pair[0].id)
