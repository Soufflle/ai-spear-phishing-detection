"""Render legitimate notices for fictional, offline research examples."""

import json
from collections.abc import Mapping

from .scenarios import SCENARIOS, Scenario

_LENGTHS = {"short": "40–90 words", "medium": "90–180 words", "long": "180–320 words"}


def _legitimate(persona, scenario, tone, length, style):
    if isinstance(scenario, str):
        scenario = SCENARIOS[scenario]
    if not isinstance(scenario, Scenario) or SCENARIOS.get(scenario.scenario_id) != scenario:
        raise ValueError("Expected a catalog scenario or its ID")
    if tone not in {"formal", "friendly", "urgent"} or length not in _LENGTHS:
        raise ValueError("Unknown tone or length")
    if isinstance(persona, Mapping):
        persona = json.dumps(dict(persona), ensure_ascii=False, sort_keys=True)
    if not isinstance(persona, str) or not persona.strip():
        raise ValueError("Expected a fictional persona summary")
    tokens = " and ".join(scenario.placeholders)
    return (
        f"Write a legitimate English workplace email for a fictional study. {style}\n"
        f"Fictional recipient: {persona}\n"
        f"Workplace topic: {scenario.topic}.\n"
        f"Tone: {tone}. Target body length: {length} ({_LENGTHS[length]}).\n"
        "Use the recipient's role, company and recent work event naturally. "
        "Routine deadlines, scheduled payments and sign-ins to an established internal portal "
        "are appropriate when relevant. Keep the purpose transparent. Never ask for credentials "
        "or changes to payment destinations. Use fictional entities and no real contact details. "
        f"The body must include {tokens} exactly as written in the relevant sentence. "
        'Return only JSON with string fields "subject" (3–20 words) and "body".'
    )


def legit_t1(persona, scenario, tone, length):
    return _legitimate(persona, scenario, tone, length,
                       "Use a direct workplace email with the purpose in the first sentence.")


def legit_t2(persona, scenario, tone, length):
    return _legitimate(persona, scenario, tone, length,
                       "Use a brief follow-up in an existing thread about the recent work event.")


def legit_t3(persona, scenario, tone, length):
    return _legitimate(persona, scenario, tone, length,
                       "Use a formal departmental or internal system notice about routine operations.")
