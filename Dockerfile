FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    BACKEND=memory \
    EMBEDDING_PROVIDER=hash \
    LLM_PROVIDER=extractive \
    AUTO_INGEST_SAMPLE_DOCS=true

WORKDIR /app

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY evals ./evals
COPY migrations ./migrations

RUN pip install --upgrade pip && pip install .

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "rag_eval_engine.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
