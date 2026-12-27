"""Configurable overlapping chunking that preserves document metadata."""

from __future__ import annotations

import re
from typing import Any

from rag_eval_engine.models import Chunk
from rag_eval_engine.textutil import stable_id, tokenize

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def chunk_document(
    *,
    document_id: str,
    source: str,
    title: str,
    content: str,
    media_type: str,
    metadata: dict[str, Any] | None = None,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    sections = _split_sections(content, media_type)
    windows = _pack_sections(sections, chunk_size=chunk_size, overlap=chunk_overlap)
    base_meta = dict(metadata or {})
    chunks: list[Chunk] = []
    for ordinal, window in enumerate(windows):
        text = window["text"].strip()
        if not text:
            continue
        chunk_meta = {
            **base_meta,
            "title": title,
            "source": source,
            "heading": window.get("heading"),
            "media_type": media_type,
            "ordinal": ordinal,
        }
        chunks.append(
            Chunk(
                id=stable_id("chk", document_id, str(ordinal), text),
                document_id=document_id,
                source=source,
                ordinal=ordinal,
                text=text,
                token_count=len(tokenize(text)),
                metadata=chunk_meta,
            )
        )
    return chunks


def _split_sections(content: str, media_type: str) -> list[dict[str, str | None]]:
    if media_type != "text/markdown":
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", content) if part.strip()]
        return [{"heading": None, "text": paragraph} for paragraph in paragraphs] or [
            {"heading": None, "text": content.strip()}
        ]

    sections: list[dict[str, str | None]] = []
    heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append({"heading": heading, "text": text})
        buffer.clear()

    for line in content.splitlines():
        match = HEADING_RE.match(line)
        if match:
            flush()
            heading = match.group(2).strip()
            buffer.append(line)
        else:
            buffer.append(line)
    flush()
    return sections or [{"heading": None, "text": content.strip()}]


def _pack_sections(
    sections: list[dict[str, str | None]],
    *,
    chunk_size: int,
    overlap: int,
) -> list[dict[str, str | None]]:
    packed: list[dict[str, str | None]] = []
    current_parts: list[str] = []
    current_heading: str | None = None
    current_len = 0

    def emit(heading: str | None, text: str) -> None:
        packed.append({"heading": heading, "text": text})

    def flush_current() -> None:
        nonlocal current_parts, current_len, current_heading
        if current_parts:
            emit(current_heading, "\n\n".join(current_parts))
        current_parts = []
        current_len = 0

    for section in sections:
        heading = section.get("heading")
        text = str(section.get("text") or "")
        pieces = _split_long_text(text, chunk_size)
        for piece in pieces:
            piece_len = len(piece)
            if current_parts and current_len + 2 + piece_len > chunk_size:
                previous = "\n\n".join(current_parts)
                flush_current()
                if overlap > 0 and previous:
                    carry = _overlap_tail(previous, overlap)
                    if carry:
                        current_parts = [carry]
                        current_len = len(carry)
                        current_heading = heading if isinstance(heading, str) else current_heading
            if not current_parts:
                current_heading = heading if isinstance(heading, str) else None
            current_parts.append(piece)
            current_len += piece_len + (2 if current_len else 0)
    flush_current()
    return packed


def _split_long_text(text: str, chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    buffer = ""
    for sentence in sentences:
        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue
        if buffer:
            pieces.append(buffer)
        if len(sentence) <= chunk_size:
            buffer = sentence
        else:
            pieces.extend(_hard_wrap(sentence, chunk_size))
            buffer = ""
    if buffer:
        pieces.append(buffer)
    return pieces


def _hard_wrap(text: str, chunk_size: int) -> list[str]:
    words = text.split()
    pieces: list[str] = []
    buffer = ""
    for word in words:
        candidate = f"{buffer} {word}".strip() if buffer else word
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                pieces.append(buffer)
            buffer = word
    if buffer:
        pieces.append(buffer)
    return pieces or [text[:chunk_size]]


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0:
        return ""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    carried: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        extra = len(sentence) + (1 if carried else 0)
        if carried and total + extra > overlap:
            break
        carried.append(sentence)
        total += extra
        if total >= overlap:
            break
    if carried:
        return " ".join(reversed(carried))
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    space = tail.find(" ")
    if space != -1 and space < len(tail) - 1:
        tail = tail[space + 1 :]
    return tail.strip()
