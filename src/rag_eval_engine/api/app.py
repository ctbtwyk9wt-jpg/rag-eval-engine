"""FastAPI application factory and process entrypoint."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from rag_eval_engine.api.middleware import RequestContextMiddleware
from rag_eval_engine.api.schemas import DocumentIngestRequest, EvalRunRequest, QueryRequest
from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.runner import gate_report, run_evaluation
from rag_eval_engine.logging import configure_logging
from rag_eval_engine.settings import Settings, get_settings

logger = logging.getLogger("rag_eval_engine.api")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _model_failure(exc: httpx.HTTPError) -> str:
    """Without this, a model service that is not running looks like a bug in this one."""
    logger.warning("model service failed", exc_info=exc)
    reason = str(exc) or type(exc).__name__
    try:
        return f"The model service at {exc.request.url} failed: {reason}"
    except RuntimeError:
        return f"The model service failed: {reason}"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = Engine(settings)
        await engine.start()
        app.state.engine = engine
        app.state.settings = settings
        app.state.metrics = engine.metrics
        logger.info("engine started", extra={"event": "startup", "backend": settings.backend})
        try:
            yield
        finally:
            await engine.stop()
            logger.info("engine stopped", extra={"event": "shutdown"})

    app = FastAPI(
        title="RAG Eval Engine",
        version="1.0.0",
        description=(
            "Hybrid RAG service with grounded generation and an automated evaluation harness."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)

    @app.exception_handler(httpx.HTTPError)
    async def model_service_failed(request: Request, exc: httpx.HTTPError) -> JSONResponse:
        return JSONResponse({"detail": _model_failure(exc)}, status_code=503)

    def engine_of(request: Request) -> Engine:
        return request.app.state.engine

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/favicon.ico")
    async def favicon() -> PlainTextResponse:
        return PlainTextResponse("", status_code=204)

    @app.get("/ready")
    async def ready(request: Request) -> dict[str, object]:
        engine = engine_of(request)
        is_ready = await engine.ready()
        if not is_ready:
            raise HTTPException(status_code=503, detail="engine not ready")
        documents = await engine.store.list_documents()
        return {
            "status": "ready",
            "backend": engine.store.backend_name,
            "documents": len(documents),
            "embedding_provider": engine.embedder.name,
            "llm_provider": engine.generator.name,
        }

    @app.get("/metrics")
    async def metrics(request: Request) -> PlainTextResponse:
        engine = engine_of(request)
        engine.metrics.set_gauge("rag_documents", float(len(await engine.store.list_documents())))
        return PlainTextResponse(engine.metrics.render(), media_type="text/plain; version=0.0.4")

    @app.post("/api/documents")
    async def ingest_document(
        payload: DocumentIngestRequest, request: Request
    ) -> dict[str, object]:
        engine = engine_of(request)
        result = await engine.ingestion.ingest_payload(
            source=payload.source,
            content=payload.content,
            media_type=payload.media_type,
            title=payload.title,
            metadata=payload.metadata,
        )
        engine.metrics.inc("rag_ingest_total")
        engine.metrics.set_gauge("rag_documents", float(len(await engine.store.list_documents())))
        return result.model_dump(mode="json")

    @app.get("/api/documents")
    async def list_documents(request: Request) -> dict[str, object]:
        engine = engine_of(request)
        documents = await engine.store.list_documents()
        return {
            "documents": [
                {
                    "id": document.id,
                    "source": document.source,
                    "title": document.title,
                    "media_type": document.media_type,
                    "content_hash": document.content_hash,
                    "chunk_count": document.chunk_count,
                    "metadata": document.metadata,
                    "updated_at": document.updated_at.isoformat(),
                    "preview": _preview(document.content),
                }
                for document in documents
            ]
        }

    @app.get("/api/documents/{document_id}")
    async def get_document(document_id: str, request: Request) -> dict[str, object]:
        engine = engine_of(request)
        document = await engine.store.get_document(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="document not found")
        chunks = await engine.store.list_chunks(document_id)
        payload = document.model_dump(mode="json")
        payload["chunks"] = [
            {
                "id": chunk.id,
                "ordinal": chunk.ordinal,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ]
        return payload

    @app.delete("/api/documents/{document_id}")
    async def delete_document(document_id: str, request: Request) -> dict[str, object]:
        engine = engine_of(request)
        deleted = await engine.store.delete_document(document_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="document not found")
        engine.metrics.inc("rag_delete_total")
        engine.metrics.set_gauge("rag_documents", float(len(await engine.store.list_documents())))
        return {"deleted": True, "id": document_id}

    @app.post("/api/query")
    async def query(payload: QueryRequest, request: Request) -> dict[str, object]:
        engine = engine_of(request)
        result = await engine.query(
            payload.query,
            k=payload.k,
            request_id=getattr(request.state, "request_id", None),
        )
        return result.model_dump(mode="json")

    @app.post("/api/query/stream")
    async def query_stream(payload: QueryRequest, request: Request) -> StreamingResponse:
        engine = engine_of(request)
        request_id = getattr(request.state, "request_id", None)

        async def events() -> AsyncIterator[str]:
            try:
                async for item in engine.stream_query(
                    payload.query, k=payload.k, request_id=request_id
                ):
                    data = json.dumps(item["data"], default=str)
                    yield f"event: {item['event']}\ndata: {data}\n\n"
            except httpx.HTTPError as exc:
                yield f"event: error\ndata: {json.dumps({'detail': _model_failure(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/api/eval/run")
    async def eval_run(payload: EvalRunRequest, request: Request) -> dict[str, object]:
        engine = engine_of(request)
        settings = request.app.state.settings
        report = await run_evaluation(engine, settings, k=payload.k)
        gate = gate_report(
            report,
            min_recall=payload.min_recall
            if payload.min_recall is not None
            else settings.eval_min_recall,
            min_mrr=payload.min_mrr if payload.min_mrr is not None else settings.eval_min_mrr,
            min_ndcg=payload.min_ndcg if payload.min_ndcg is not None else settings.eval_min_ndcg,
            min_groundedness=(
                payload.min_groundedness
                if payload.min_groundedness is not None
                else settings.eval_min_groundedness
            ),
            min_answer_accuracy=(
                payload.min_answer_accuracy
                if payload.min_answer_accuracy is not None
                else settings.eval_min_answer_accuracy
            ),
            min_refusal_rate=(
                payload.min_refusal_rate
                if payload.min_refusal_rate is not None
                else settings.eval_min_refusal_rate
            ),
        )
        report["gate"] = gate
        engine.metrics.inc("rag_eval_runs_total")
        return report

    @app.get("/api/eval/latest")
    async def eval_latest(request: Request) -> dict[str, object]:
        engine = engine_of(request)
        report = await engine.store.latest_eval_report()
        if report is None:
            return {"available": False}
        return report

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


def _preview(content: str, limit: int = 180) -> str:
    lines = []
    for raw in content.splitlines():
        line = raw.strip().lstrip("#").strip()
        if line:
            lines.append(line)
        if sum(len(item) for item in lines) >= limit:
            break
    preview = " ".join(lines)
    if len(preview) > limit:
        return preview[: limit - 1].rstrip() + "…"
    return preview


app = create_app()


def run() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "rag_eval_engine.api.app:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
