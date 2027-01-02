"""PostgreSQL + pgvector storage backend."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from rag_eval_engine.models import Chunk, Document, utcnow
from rag_eval_engine.settings import Settings


class PostgresStore:
    backend_name = "postgres"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pool = None
        self._ready = False

    async def connect(self) -> None:
        import psycopg
        from pgvector.psycopg import register_vector_async
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        async with await psycopg.AsyncConnection.connect(self.settings.database_url) as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.commit()

        async def _configure(conn) -> None:  # type: ignore[no-untyped-def]
            await register_vector_async(conn)

        self._pool = AsyncConnectionPool(
            conninfo=self.settings.database_url,
            min_size=1,
            max_size=8,
            kwargs={"row_factory": dict_row},
            configure=_configure,
            open=False,
        )
        await self._pool.open()
        await self._apply_schema()
        self._ready = True

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
        self._ready = False

    async def ready(self) -> bool:
        if not self._ready or self._pool is None:
            return False
        try:
            async with self._pool.connection() as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception:
            return False

    async def get_document(self, document_id: str) -> Document | None:
        row = await self._fetchone("SELECT * FROM documents WHERE id = %s", (document_id,))
        return self._document_from_row(row) if row else None

    async def get_by_source(self, source: str) -> Document | None:
        row = await self._fetchone("SELECT * FROM documents WHERE source = %s", (source,))
        return self._document_from_row(row) if row else None

    async def list_documents(self) -> list[Document]:
        rows = await self._fetchall("SELECT * FROM documents ORDER BY source")
        return [self._document_from_row(row) for row in rows]

    async def list_chunks(self, document_id: str | None = None) -> list[Chunk]:
        if document_id is None:
            rows = await self._fetchall("SELECT * FROM chunks ORDER BY source, ordinal, id")
        else:
            rows = await self._fetchall(
                "SELECT * FROM chunks WHERE document_id = %s ORDER BY ordinal, id",
                (document_id,),
            )
        return [self._chunk_from_row(row) for row in rows]

    async def candidate_chunks(
        self,
        query: str,
        query_embedding: list[float],
        *,
        limit: int = 40,
    ) -> list[Chunk]:
        """Fetch a union of pgvector ANN hits and full-text hits for reranking."""
        vector_rows = await self._fetchall(
            """
            SELECT * FROM chunks
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (query_embedding, limit),
        )
        # Any shared word makes a candidate: a passage rarely has every word of the question, which
        # is what plainto_tsquery alone asks for.
        lexical_rows = await self._fetchall(
            """
            SELECT chunks.* FROM chunks,
                CAST(replace(plainto_tsquery('english', %s)::text, '&', '|') AS tsquery) AS wanted
            WHERE tsv @@ wanted
            ORDER BY ts_rank(tsv, wanted) DESC, id
            LIMIT %s
            """,
            (query, limit),
        )
        merged: dict[str, Chunk] = {}
        for row in [*vector_rows, *lexical_rows]:
            chunk = self._chunk_from_row(row)
            merged[chunk.id] = chunk
        if not merged:
            return await self.list_chunks()
        return list(merged.values())

    async def upsert_document(self, document: Document, chunks: list[Chunk]) -> None:
        assert self._pool is not None
        async with self._pool.connection() as conn, conn.transaction():
            existing = await conn.execute(
                "SELECT id FROM documents WHERE source = %s", (document.source,)
            )
            previous = await existing.fetchone()
            if previous and previous["id"] != document.id:
                await conn.execute("DELETE FROM documents WHERE id = %s", (previous["id"],))
            await conn.execute(
                """
                    INSERT INTO documents (
                        id, source, title, content, content_hash, media_type,
                        metadata, chunk_count, created_at, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        source = EXCLUDED.source,
                        title = EXCLUDED.title,
                        content = EXCLUDED.content,
                        content_hash = EXCLUDED.content_hash,
                        media_type = EXCLUDED.media_type,
                        metadata = EXCLUDED.metadata,
                        chunk_count = EXCLUDED.chunk_count,
                        updated_at = EXCLUDED.updated_at
                    """,
                (
                    document.id,
                    document.source,
                    document.title,
                    document.content,
                    document.content_hash,
                    document.media_type,
                    json.dumps(document.metadata),
                    len(chunks),
                    document.created_at,
                    document.updated_at,
                ),
            )
            await conn.execute("DELETE FROM chunks WHERE document_id = %s", (document.id,))
            for chunk in chunks:
                await conn.execute(
                    """
                        INSERT INTO chunks (
                            id, document_id, source, ordinal, text, token_count, metadata, embedding
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                        """,
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.source,
                        chunk.ordinal,
                        chunk.text,
                        chunk.token_count,
                        json.dumps(chunk.metadata),
                        chunk.embedding,
                    ),
                )

    async def delete_document(self, document_id: str) -> bool:
        assert self._pool is not None
        async with self._pool.connection() as conn:
            result = await conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            return result.rowcount > 0

    async def save_eval_report(self, report: dict[str, Any]) -> None:
        assert self._pool is not None
        run_id = str(report.get("run_id") or utcnow().isoformat())
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO eval_runs (id, report) VALUES (%s, %s::jsonb)",
                (run_id, json.dumps(report, default=str)),
            )

    async def latest_eval_report(self) -> dict[str, Any] | None:
        row = await self._fetchone("SELECT report FROM eval_runs ORDER BY created_at DESC LIMIT 1")
        if not row:
            return None
        report = row["report"]
        return report if isinstance(report, dict) else json.loads(report)

    async def _apply_schema(self) -> None:
        assert self._pool is not None
        dim = self.settings.embedding_dim
        async with self._pool.connection() as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    source TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({int(dim)}),
                    tsv tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(text, ''))
                    ) STORED
                )
                """
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id)"
            )
            await conn.execute("CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks (source)")
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv)"
            )
            await conn.execute(
                """
                CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
                    ON chunks USING hnsw (embedding vector_cosine_ops)
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id TEXT PRIMARY KEY,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    report JSONB NOT NULL
                )
                """
            )
            current = await conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'embedding_dim'"
            )
            row = await current.fetchone()
            if row and int(row["value"]) != dim:
                raise RuntimeError(
                    f"Existing pgvector dimension {row['value']} does not match "
                    f"EMBEDDING_DIM={dim}. Recreate the database or restore the original dim."
                )
            await conn.execute(
                """
                INSERT INTO schema_meta (key, value) VALUES ('embedding_dim', %s)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                """,
                (str(dim),),
            )
            await conn.execute(
                """
                INSERT INTO schema_meta (key, value) VALUES ('migration', '001_init.sql')
                ON CONFLICT (key) DO NOTHING
                """
            )

    async def _fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        assert self._pool is not None
        async with self._pool.connection() as conn:
            result = await conn.execute(sql, params)
            return await result.fetchone()

    async def _fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        assert self._pool is not None
        async with self._pool.connection() as conn:
            result = await conn.execute(sql, params)
            return list(await result.fetchall())

    def _document_from_row(self, row: dict[str, Any]) -> Document:
        metadata = row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        return Document(
            id=row["id"],
            source=row["source"],
            title=row["title"],
            content=row["content"],
            content_hash=row["content_hash"],
            media_type=row["media_type"],
            metadata=metadata or {},
            chunk_count=row["chunk_count"],
            created_at=_as_datetime(row["created_at"]),
            updated_at=_as_datetime(row["updated_at"]),
        )

    def _chunk_from_row(self, row: dict[str, Any]) -> Chunk:
        metadata = row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        embedding = row.get("embedding")
        if embedding is not None and not isinstance(embedding, list):
            embedding = embedding.to_list() if hasattr(embedding, "to_list") else list(embedding)
        return Chunk(
            id=row["id"],
            document_id=row["document_id"],
            source=row["source"],
            ordinal=row["ordinal"],
            text=row["text"],
            token_count=row["token_count"],
            metadata=metadata or {},
            embedding=embedding,
        )


def _as_datetime(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value)
