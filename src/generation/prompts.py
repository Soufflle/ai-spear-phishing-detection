"""Instructions for strictly legitimate, informational research examples."""

from .scenarios import SCENARIOS


def _legitimate(scenario_id: str, style: str) -> str:
    scenario = SCENARIOS[scenario_id]
    tokens = " and ".join(scenario.placeholders)
    return (
        f"Write a routine English workplace notice about {scenario.topic}. {style} "
        f"The body must include {tokens} exactly as written, as informational references. "
        "Use only fictional names. Do not include real contacts, domains, brands, requests "
        "for sensitive information, payments, sign-ins or urgent actions. "
        "Return a JSON object with a subject of 3–20 words and a body of 20–500 words."
    )


def legit_t1(scenario_id: str) -> str:
    return _legitimate(scenario_id, "Lead with a concise summary of the update.")


def legit_t2(scenario_id: str) -> str:
    return _legitimate(scenario_id, "Start with background and then describe the schedule.")


def legit_t3(scenario_id: str) -> str:
    return _legitimate(scenario_id, "Use a short question and answer for the team bulletin.")
