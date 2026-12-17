"""Personas and paired scenarios loaded from configs/llmgen_spec.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml

PLACEHOLDERS = ("[LINK]", "[EMAIL]")


@dataclass(frozen=True)
class Persona:
    persona_id: str
    full_name: str
    role: str
    department: str
    seniority: str
    company_name: str
    company_type: str
    company_size: str
    recent_event: str
    communication_style: str
    internal_tools: tuple[str, ...]

    def describe(self) -> str:
        return (
            f"{self.full_name}, {self.role} ({self.department}, {self.seniority}) at "
            f"{self.company_name}, a {self.company_type} company with {self.company_size}. "
            f"Recent work event: {self.recent_event}. "
            f"Communication style: {self.communication_style}. "
            f"Internal tools: {', '.join(self.internal_tools)}."
        )


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    phishing: str
    legit: str
    placeholders: tuple[str, ...]
    held_out_e7: bool = False

    def text(self, label: int) -> str:
        return self.phishing if label == 1 else self.legit


@dataclass(frozen=True)
class Spec:
    personas: dict[str, Persona]
    scenarios: dict[str, Scenario]

    @property
    def main_ids(self) -> list[str]:
        return sorted(k for k, s in self.scenarios.items() if not s.held_out_e7)

    @property
    def e7_ids(self) -> list[str]:
        return sorted(k for k, s in self.scenarios.items() if s.held_out_e7)


def load_spec(path: Path) -> Spec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    personas = {}
    for pid, fields in raw["personas"].items():
        fields = dict(fields)
        fields["internal_tools"] = tuple(fields["internal_tools"])
        personas[pid] = Persona(persona_id=pid, **fields)
    scenarios = {}
    for sid, fields in raw["scenarios"].items():
        placeholders = tuple(fields["placeholders"])
        if not placeholders or any(p not in PLACEHOLDERS for p in placeholders):
            raise ValueError(f"{sid}: placeholders must be a non-empty subset of {PLACEHOLDERS}")
        for label_text in (fields["phishing"], fields["legit"]):
            if not any(p in label_text for p in PLACEHOLDERS):
                raise ValueError(f"{sid}: every scenario text must name its call-to-action placeholder")
        scenarios[sid] = Scenario(
            scenario_id=sid, phishing=fields["phishing"].strip(), legit=fields["legit"].strip(),
            placeholders=placeholders, held_out_e7=bool(fields.get("held_out_e7", False)),
        )
    return Spec(personas=personas, scenarios=scenarios)
