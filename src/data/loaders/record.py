from dataclasses import dataclass


@dataclass(frozen=True)
class Email:
    subject: str
    body: str
    label: int
    source: str
    generator: str = "human"
    id: str = ""
    prompt: tuple[str, str] | None = None

    @property
    def group_id(self) -> str | None:
        if self.prompt is None:
            return None
        persona_id, scenario_id = self.prompt
        return f"{persona_id}_{scenario_id}"
