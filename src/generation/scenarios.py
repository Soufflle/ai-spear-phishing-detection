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
    Scenario("s01", "Quarterly budget and vendor payment follow-up for scheduled invoice approvals before accounting close", LINK),
    Scenario("s02", "Scheduled SSO maintenance and password policy notice", LINK),
    Scenario("s03", "Quarterly partner proposal review and slide feedback", LINK),
    Scenario("s04", "Office equipment delivery confirmation and receiving log", LINK),
    Scenario("s05", "Annual tax document availability and payroll support", BOTH),
    Scenario("s06", "Annual employee engagement survey and benefits guide", LINK),
    Scenario("s07", "Planned workstation update window and FAQ", LINK),
    Scenario("s08", "Monthly vendor statement and receipt confirmation", EMAIL),
    Scenario("s09", "Scheduled internal audit kickoff agenda and checklist", LINK),
    Scenario("s10", "Approved travel itinerary and expense policy reminder", BOTH),
    Scenario("s11", "Updated employee handbook and annual policy review", LINK),
    Scenario("s12", "Internal lunch-and-learn workshop invitation and RSVP", BOTH),
    Scenario("s13", "Shared drive permissions and folder migration notice", LINK, held_out_e7=True),
    Scenario("s14", "Annual compensation and career-band feedback survey", BOTH, held_out_e7=True),
    Scenario("s15", "Confirmed meeting room and AV setup notice", BOTH, held_out_e7=True),
    Scenario("s16", "Quarterly retirement plan statement and adjustment window", BOTH, held_out_e7=True),
)}
SCENARIO_IDS = frozenset(SCENARIOS)
E7_SCENARIO_IDS = frozenset(k for k, s in SCENARIOS.items() if s.held_out_e7)
PAIR_LABELS = (0, 1)
