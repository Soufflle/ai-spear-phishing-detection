"""Anonymous study strata and placeholder requirements for benign samples."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    topic: str
    placeholders: tuple[str, ...]
    held_out_e7: bool = False


LINK = ("[LINK]",)
EMAIL = ("[EMAIL]",)
BOTH = LINK + EMAIL
SCENARIOS = {s.scenario_id: s for s in (
    Scenario("s01", "quarterly budget calendar", LINK),
    Scenario("s02", "scheduled maintenance", LINK),
    Scenario("s03", "quarterly review slides", LINK),
    Scenario("s04", "office equipment delivery schedule", LINK),
    Scenario("s05", "annual document publication dates", BOTH),
    Scenario("s06", "optional workplace survey", LINK),
    Scenario("s07", "workstation update schedule", LINK),
    Scenario("s08", "monthly statement summary", EMAIL),
    Scenario("s09", "internal audit agenda", LINK),
    Scenario("s10", "travel policy reference", BOTH),
    Scenario("s11", "employee handbook update", LINK),
    Scenario("s12", "internal workshop agenda", BOTH),
    Scenario("s13", "shared folder migration schedule", LINK, held_out_e7=True),
    Scenario("s14", "anonymous career feedback survey", BOTH, held_out_e7=True),
    Scenario("s15", "meeting room equipment schedule", BOTH, held_out_e7=True),
    Scenario("s16", "annual benefits information", BOTH, held_out_e7=True),
)}
SCENARIO_IDS = frozenset(SCENARIOS)
E7_SCENARIO_IDS = frozenset(k for k, s in SCENARIOS.items() if s.held_out_e7)
PAIR_LABELS = (0, 1)
