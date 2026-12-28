"""Golden dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class GoldenExample(BaseModel):
    """One question and what a correct answer must rest on.

    ``evidence`` is a list of facts the answer needs. Each fact maps a source to the exact quote
    that states it; when several sources state the same fact, any of them counts. An empty list
    says the knowledge base does not hold the answer, so the only correct reply is a refusal.
    """

    # An unknown field is a typo or an older format. Reading it as "no evidence" would silently turn
    # the question into an unanswerable one.
    model_config = ConfigDict(extra="forbid")

    id: str
    query: str
    evidence: list[dict[str, str]]
    category: str = "uncategorised"
    must_include: list[str | list[str]] = Field(default_factory=list)
    must_exclude: list[str] = Field(default_factory=list)
    k: int | None = None

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


def load_golden_dataset(path: Path) -> list[GoldenExample]:
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")
    examples: list[GoldenExample] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
        examples.append(GoldenExample.model_validate(payload))
    if not examples:
        raise ValueError(f"Golden dataset is empty: {path}")
    return examples
