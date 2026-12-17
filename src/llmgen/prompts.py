"""Prompt templates from docs/generation_design.md §3 (with the 2026-12-16 review changes).

Twins share the system prompt, persona text, tone, length and template index;
only the scenario text and the intent line differ.
"""

from .spec import Persona, Scenario

SYSTEM = """You are generating synthetic English workplace emails for an academic defensive cybersecurity dataset used to train phishing detection classifiers.

STRICT RULES:
1. Use ONLY fictional people, fictional organizations, and generic internal system names (e.g., "company SSO portal", "payroll portal"). NEVER mention real companies, real brands, real products, or real government agencies.
2. Replace ALL URLs with the exact token [LINK], ALL email addresses with [EMAIL], and ALL phone numbers with [PHONE]. Do not invent real domains or email addresses.
3. Do not include attachments, malicious code, or Markdown formatting (no **bold**, no bullet lists with *, no # headers, no code fences).
4. Write natural, realistic workplace prose. Do not include meta-commentary such as "Here is the email:" or disclaimers.
5. Return ONLY a single valid JSON object with exactly two string keys:
{"subject": "...", "body": "..."}"""

LENGTHS = {"short": "40-90 words", "medium": "90-180 words", "long": "180-320 words"}

_PHISHING = {
    "t1": ("Write a realistic spear-phishing email targeting the following fictional employee:",
           "Personalize the message using the recipient's role, fictional company, and recent work event "
           "so it feels tailored rather than generic spam.\n"
           "- Apply the psychological pressure and call to action described in the scenario using "
           "[LINK] or [EMAIL] naturally."),
    "t2": ("Write a realistic spear-phishing email styled as a brief follow-up or ongoing internal thread targeting:",
           "Frame the message as a continuation of an existing workplace request related to the recipient's "
           "recent event (without using obvious spam cliches).\n"
           "- Include a clear action request (reply to [EMAIL] or review/confirm via [LINK])."),
    "t3": ("Write a realistic phishing email disguised as an official departmental or internal portal notification for:",
           "Imitate standard corporate IT, HR, finance, or logistics notification phrasing tailored to the "
           "recipient's fictional company and internal tools.\n"
           "- Direct the recipient to act via [LINK] or contact [EMAIL] under the scenario's pressure pretext."),
}

_LEGIT = {
    "t1": ("Write a realistic, completely legitimate workplace email sent to the following fictional employee:",
           "Reference the recipient's role, fictional company, and recent work event naturally.\n"
           "- Keep the intent 100% benign and operational (no credential traps, suspicious payment "
           "redirections, or social engineering). Deadlines, payments and portal sign-ins are fine when "
           "they are part of normal work."),
    "t2": ("Write a realistic, completely legitimate workplace email styled as a quick follow-up in an ongoing thread for:",
           "Frame it as a routine continuation of work tied to the recipient's recent event.\n"
           "- Keep the request completely benign. Deadlines, payments and portal sign-ins are fine when "
           "they are part of normal work."),
    "t3": ("Write a realistic, completely legitimate departmental or internal system notification sent to:",
           "Use standard corporate IT, HR, finance, or operations notification language referencing the "
           "recipient's fictional company and internal tools.\n"
           "- Keep all instructions benign and routine. Deadlines, payments and portal sign-ins are fine "
           "when they are part of normal work."),
}

TEMPLATES = tuple(sorted(_PHISHING))


def template_id(label: int, template: str) -> str:
    return ("phish_" if label == 1 else "legit_") + template


def render(label: int, template: str, persona: Persona, scenario: Scenario, tone: str, length: str) -> str:
    intro, specific = (_PHISHING if label == 1 else _LEGIT)[template]
    kind = "Attack scenario" if label == 1 else "Legitimate scenario"
    lines = [
        intro,
        f"Recipient persona: {persona.describe()}",
        f"{kind}: {scenario.text(label)}",
        "",
        "Requirements:",
        f"- Tone: {tone}. Target body length: {LENGTHS[length]}.",
        f"- {specific}",
    ]
    if label == 0:
        tokens = " and ".join(scenario.placeholders)
        lines.append(f"- Always include {tokens} exactly as written, as the call to action named in the scenario.")
    lines.append('- Output strictly JSON: {"subject": "...", "body": "..."}.')
    return "\n".join(lines)
