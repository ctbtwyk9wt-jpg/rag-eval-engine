"""Idempotent document ingestion with content-hash upserts."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from rag_eval_engine.embeddings.base import Embedder
from rag_eval_engine.ingestion.chunking import chunk_document
from rag_eval_engine.ingestion.loaders import SUPPORTED_SUFFIXES, load_path, parse_document
from rag_eval_engine.models import Document, IngestResult, utcnow
from rag_eval_engine.settings import Settings
from rag_eval_engine.store.base import DocumentStore
from rag_eval_engine.textutil import sha256_text, stable_id

OUTDATED_RE = re.compile(
    r"^\W*status\W+(?:archived|deprecated|obsolete|replaced|retired|superseded|withdrawn)\b",
    re.IGNORECASE | re.MULTILINE,
)
# Part of the stored version: documents are ingested again when what we store about them changes.
FORMAT = 2


def _is_outdated(content: str) -> bool:
    """Whether the lines before the first section say so. Later ones are about something else."""
    intro = re.split(r"^##", content, maxsplit=1, flags=re.MULTILINE)[0][:500]
    return OUTDATED_RE.search(intro) is not None


class IngestionPipeline:
    def __init__(self, store: DocumentStore, embedder: Embedder, settings: Settings) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings

    async def ingest_payload(
        self,
        *,
        source: str,
        content: str,
        media_type: str = "text/plain",
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        parsed = parse_document(
            source=source,
            raw=content,
            media_type=media_type,
            title=title,
            metadata=metadata,
        )
        content_hash = sha256_text(parsed["content"])
        existing = await self.store.get_by_source(parsed["source"])
        # Vectors from two models cannot be compared, so a changed model means embedding again.
        embedded_by = f"{self.embedder.name}/{FORMAT}"
        same_model = existing and existing.metadata.get("embedded_by") == embedded_by
        if existing and same_model and existing.content_hash == content_hash:
            return IngestResult(document=existing, created=False, replaced=False, skipped=True)

        document_id = existing.id if existing else stable_id("doc", parsed["source"])
        now = utcnow()
        document = Document(
            id=document_id,
            source=parsed["source"],
            title=parsed["title"],
            content=parsed["content"],
            content_hash=content_hash,
            media_type=parsed["media_type"],
            metadata={
                "outdated": _is_outdated(parsed["content"]),
                **parsed["metadata"],
                "embedded_by": embedded_by,
            },
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        chunks = chunk_document(
            document_id=document.id,
            source=document.source,
            title=document.title,
            content=document.content,
            media_type=document.media_type,
            metadata=document.metadata,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        embeddings = self.embedder.embed_many([chunk.passage for chunk in chunks])
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            chunk.embedding = embedding
        document.chunk_count = len(chunks)
        await self.store.upsert_document(document, chunks)
        return IngestResult(
            document=document,
            created=existing is None,
            replaced=existing is not None,
            skipped=False,
        )

    async def ingest_directory(self, directory: Path) -> list[IngestResult]:
        results: list[IngestResult] = []
        paths = await asyncio.to_thread(_list_supported_files, directory)
        for path in paths:
            parsed = await asyncio.to_thread(load_path, path)
            raw = await asyncio.to_thread(path.read_text, encoding="utf-8")
            results.append(
                await self.ingest_payload(
                    source=parsed["source"],
                    content=(
                        raw if parsed["media_type"] == "application/json" else parsed["content"]
                    ),
                    media_type=parsed["media_type"],
                    title=parsed["title"],
                    metadata=parsed["metadata"],
                )
            )
        return results


def _list_supported_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return [
        path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]
