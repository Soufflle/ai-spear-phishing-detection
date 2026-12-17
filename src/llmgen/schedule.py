"""Deterministic paired slot schedule (docs/generation_design.md §4.2).

One slot = one (persona, scenario, tone, length, template, temperature) tuple that is
rendered twice: as a phishing email and as its legitimate twin. The same schedule is
used for every generator, so generators are compared on identical prompts.
"""

import random
from dataclasses import dataclass

from .prompts import TEMPLATES
from .spec import Spec


@dataclass(frozen=True)
class Slot:
    index: int
    pool: str  # "main" (s01-s12) or "e7" (held-out s13-s16)
    persona_id: str
    scenario_id: str
    tone: str
    length: str
    template: str
    temperature: float

    @property
    def group_id(self) -> str:
        return f"{self.persona_id}_{self.scenario_id}"


def _weighted(rng: random.Random, weights: dict[str, float]) -> str:
    keys = sorted(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys], k=1)[0]


def _pool_slots(rng, spec, scenario_ids, n_pairs, pool, start, cfg):
    groups = [(p, s) for s in scenario_ids for p in sorted(spec.personas)]
    if n_pairs <= 0:
        return []
    rng.shuffle(groups)
    base, extra = divmod(n_pairs, len(groups))
    max_unique = len(cfg["tone_weights"]) * len(cfg["length_weights"]) * len(TEMPLATES) * len(cfg["temperatures"])
    if base + (1 if extra else 0) > max_unique:
        raise ValueError("More pairs per group than unique variation tuples")
    per_group = []
    for g, (persona_id, scenario_id) in enumerate(groups):
        used, combos = set(), []
        for _ in range(base + (1 if g < extra else 0)):
            while True:
                combo = (
                    _weighted(rng, cfg["tone_weights"]),
                    _weighted(rng, cfg["length_weights"]),
                    rng.choice(TEMPLATES),
                    rng.choice(cfg["temperatures"]),
                )
                if combo not in used:
                    used.add(combo)
                    combos.append((persona_id, scenario_id) + combo)
                    break
        per_group.append(combos)
    # Round-robin order: stopping early (e.g. the 500-pair fallback) still covers every group evenly.
    slots = []
    for round_ in range(max(len(c) for c in per_group)):
        for combos in per_group:
            if round_ < len(combos):
                persona_id, scenario_id, tone, length, template, temperature = combos[round_]
                slots.append(Slot(start + len(slots), pool, persona_id, scenario_id, tone, length,
                                  template, float(temperature)))
    return slots


def build_schedule(spec: Spec, cfg: dict) -> list[Slot]:
    rng = random.Random(cfg["seed"])
    main = _pool_slots(rng, spec, spec.main_ids, cfg["pairs_main"], "main", 0, cfg)
    e7 = _pool_slots(rng, spec, spec.e7_ids, cfg["pairs_e7"], "e7", len(main), cfg)
    return main + e7
