"""Request ID, structured access logs, and latency metrics."""

from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from rag_eval_engine.logging import request_id_ctx

logger = logging.getLogger("rag_eval_engine.http")


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_ctx.set(request_id)
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request failed",
                extra={"method": request.method, "path": request.url.path, "event": "http_error"},
            )
            raise
        else:
            latency_ms = (time.perf_counter() - started) * 1000
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "request complete",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": round(latency_ms, 3),
                    "event": "http_request",
                },
            )
            metrics = getattr(request.app.state, "metrics", None)
            if metrics is not None:
                metrics.inc(
                    "rag_http_requests_total",
                    method=request.method,
                    path=request.url.path,
                    status=str(response.status_code),
                )
                metrics.observe_latency(
                    "rag_http_latency",
                    latency_ms,
                    method=request.method,
                    path=request.url.path,
                )
            return response
        finally:
            request_id_ctx.reset(token)
