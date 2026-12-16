"""Read local, previously labeled research records without any network access."""

from pathlib import Path
from typing import Iterable, Protocol


class CorpusClient(Protocol):
    def records(self, generator: str) -> Iterable[str]: ...


class LocalCorpus:
    def __init__(self, directory: Path):
        self.directory = directory

    def records(self, generator: str) -> Iterable[str]:
        with (self.directory / f"{generator}.jsonl").open(encoding="utf-8-sig") as stream:
            yield from stream
