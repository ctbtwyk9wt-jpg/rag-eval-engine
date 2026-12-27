"""In-memory store for zero-dependency local demo and deterministic tests."""

from __future__ import annotations

import asyncio
from typing import Any

from rag_eval_engine.models import Chunk, Document


class MemoryStore:
    backend_name = "memory"

    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self._by_source: dict[str, str] = {}
        self._chunks: dict[str, list[Chunk]] = {}
        self._latest_eval: dict[str, Any] | None = None
        self._lock = asyncio.Lock()
        self._ready = False

    async def connect(self) -> None:
        self._ready = True

    async def close(self) -> None:
        self._ready = False

    async def ready(self) -> bool:
        return self._ready

    async def get_document(self, document_id: str) -> Document | None:
        async with self._lock:
            document = self._documents.get(document_id)
            return document.model_copy(deep=True) if document else None

    async def get_by_source(self, source: str) -> Document | None:
        async with self._lock:
            document_id = self._by_source.get(source)
            if not document_id:
                return None
            return self._documents[document_id].model_copy(deep=True)

    async def list_documents(self) -> list[Document]:
        async with self._lock:
            documents = [document.model_copy(deep=True) for document in self._documents.values()]
        documents.sort(key=lambda item: item.source)
        return documents

    async def list_chunks(self, document_id: str | None = None) -> list[Chunk]:
        async with self._lock:
            if document_id is not None:
                chunks = [
                    chunk.model_copy(deep=True) for chunk in self._chunks.get(document_id, [])
                ]
            else:
                chunks = [
                    chunk.model_copy(deep=True)
                    for group in self._chunks.values()
                    for chunk in group
                ]
        chunks.sort(key=lambda item: (item.source, item.ordinal, item.id))
        return chunks

    async def upsert_document(self, document: Document, chunks: list[Chunk]) -> None:
        async with self._lock:
            previous_id = self._by_source.get(document.source)
            if previous_id and previous_id != document.id:
                self._documents.pop(previous_id, None)
                self._chunks.pop(previous_id, None)
            stored = document.model_copy(deep=True)
            stored.chunk_count = len(chunks)
            self._documents[document.id] = stored
            self._by_source[document.source] = document.id
            self._chunks[document.id] = [chunk.model_copy(deep=True) for chunk in chunks]

    async def delete_document(self, document_id: str) -> bool:
        async with self._lock:
            document = self._documents.pop(document_id, None)
            if document is None:
                return False
            self._by_source.pop(document.source, None)
            self._chunks.pop(document_id, None)
            return True

    async def save_eval_report(self, report: dict[str, Any]) -> None:
        async with self._lock:
            self._latest_eval = dict(report)

    async def latest_eval_report(self) -> dict[str, Any] | None:
        async with self._lock:
            return dict(self._latest_eval) if self._latest_eval else None
