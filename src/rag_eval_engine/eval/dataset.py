"""Golden dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class GoldenExample(BaseModel):
    id: str
    query: str
    relevant_sources: list[str]
    must_include: list[str] = Field(default_factory=list)
    k: int | None = None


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
