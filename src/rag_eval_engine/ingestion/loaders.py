"""Load Markdown, plain text, and JSON documents into a normalized payload."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".json"}


class DocumentParseError(ValueError):
    """Raised when a document cannot be parsed into ingestible text."""


def media_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return "text/markdown"
    if suffix == ".json":
        return "application/json"
    return "text/plain"


def parse_document(
    *,
    source: str,
    raw: str,
    media_type: str,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = dict(metadata or {})
    media_type = media_type.lower()

    if media_type == "application/json" or source.lower().endswith(".json"):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DocumentParseError(f"Invalid JSON in {source}: {exc}") from exc
        if isinstance(payload, dict):
            content = str(
                payload.get("content") or payload.get("text") or payload.get("body") or ""
            )
            if not content:
                content = json.dumps(payload, indent=2, sort_keys=True)
            title = title or str(payload.get("title") or payload.get("name") or Path(source).stem)
            extra = payload.get("metadata")
            if isinstance(extra, dict):
                metadata = {**extra, **metadata}
        elif isinstance(payload, list):
            content = json.dumps(payload, indent=2)
            title = title or Path(source).stem
        else:
            content = str(payload)
            title = title or Path(source).stem
        media_type = "application/json"
    else:
        content = raw
        title = title or _title_from_text(content, source)

    content = content.strip()
    if not content:
        raise DocumentParseError(f"Document {source} is empty")

    metadata.setdefault("source", source)
    metadata.setdefault("media_type", media_type)
    return {
        "source": source,
        "title": title,
        "content": content,
        "media_type": media_type,
        "metadata": metadata,
    }


def load_path(path: Path) -> dict[str, Any]:
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise DocumentParseError(f"Unsupported document type: {path.suffix}")
    raw = path.read_text(encoding="utf-8")
    return parse_document(source=path.name, raw=raw, media_type=media_type_for(path))


def _title_from_text(content: str, source: str) -> str:
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or Path(source).stem
        if stripped:
            return stripped[:80]
    return Path(source).stem.replace("-", " ").replace("_", " ").title()
