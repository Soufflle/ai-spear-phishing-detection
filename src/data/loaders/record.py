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
