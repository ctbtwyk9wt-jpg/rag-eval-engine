# RAG Eval Engine

[![CI](https://github.com/ctbtwyk9wt-jpg/rag-eval-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ctbtwyk9wt-jpg/rag-eval-engine/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)
![pgvector](https://img.shields.io/badge/pgvector-pg16-336791.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

Production-style retrieval-augmented generation service with hybrid search, grounded citations, and an automated evaluation harness that fails CI when quality regresses.

The default path needs no API keys: an in-memory store, a deterministic hashing embedder, and an extractive generator make local demo, tests, and the eval gate fully reproducible. Swap in PostgreSQL + `pgvector`, OpenAI-compatible APIs, or Ollama when you want the production backends.

## Architecture

```mermaid
flowchart LR
    ingest[Ingestion and chunking] --> store[(Memory or PostgreSQL + pgvector)]
    query[Query] --> hybrid[Hybrid retrieval]
    store --> hybrid
    hybrid --> bm25[BM25 lexical]
    hybrid --> dense[Dense cosine]
    bm25 --> rrf[Reciprocal Rank Fusion]
    dense --> rrf
    rrf --> gen[Grounded generator]
    gen --> cites[Citation verification]
    cites --> api[FastAPI JSON and SSE]
    golden[Golden dataset] --> eval[Eval harness]
    api --> eval
    eval --> gate[CI regression gate]
```

Request flow:

1. Documents are parsed from Markdown, plain text, or JSON, chunked with overlap, and upserted by content hash.
2. Retrieval scores every candidate with Okapi BM25 and cosine similarity, then fuses the ranked lists with RRF (`k = 60`).
3. Generation emits inline citations (`[1]`, `[2]`) and a post-check flags hallucinated citation indices.
4. The eval harness scores Recall@K, MRR, NDCG@K, citation coverage, groundedness, and latency percentiles.

## Verified evaluation report

Measured locally with:

```bash
python -m rag_eval_engine.eval --fail-under --min-recall 0.75 --min-mrr 0.60 --min-ndcg 0.70 --min-groundedness 0.70
```

Backend `memory`, embeddings `hash`, generator `extractive`, `K = 5`, 20 golden questions over `data/sample_docs/`.

| Metric | Value |
| --- | ---: |
| Recall@K | 1.0000 |
| MRR | 1.0000 |
| NDCG@K | 1.0000 |
| Citation coverage | 1.0000 |
| Token groundedness | 1.0000 |
| Claim groundedness | 1.0000 |
| Groundedness | 1.0000 |
| Must-include rate | 1.0000 |
| Citation OK rate | 1.0000 |
| Latency P50 | 11.745 ms |
| Latency P95 | 12.080 ms |

CI gate thresholds: Recall@K ≥ 0.75, MRR ≥ 0.60, NDCG@K ≥ 0.70, groundedness ≥ 0.70. The command exits non-zero if any check fails.

## Quickstart

### Zero-key local demo

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
uvicorn rag_eval_engine.api.app:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000). The sample Helios knowledge base is ingested on startup.

### Docker Compose (FastAPI + pgvector)

```bash
docker compose up --build
```

This starts `pgvector/pgvector:pg16` and the API with `BACKEND=postgres`. The UI is still served at [http://localhost:8000](http://localhost:8000).

### Optional hosted models

```bash
export EMBEDDING_PROVIDER=openai
export LLM_PROVIDER=openai
export OPENAI_API_KEY=sk-...
export EMBEDDING_DIM=1536
```

Ollama uses `EMBEDDING_PROVIDER=ollama` and `LLM_PROVIDER=ollama`. Changing embedding dimension requires a fresh pgvector schema.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness |
| `GET` | `/ready` | Readiness, backend, and document count |
| `GET` | `/metrics` | Prometheus text metrics |
| `POST` | `/api/documents` | Idempotent ingest / upsert |
| `GET` | `/api/documents` | List documents |
| `GET` | `/api/documents/{id}` | Document plus chunks |
| `DELETE` | `/api/documents/{id}` | Delete document and chunks |
| `POST` | `/api/query` | Hybrid retrieval + grounded answer |
| `POST` | `/api/query/stream` | Same path over Server-Sent Events |
| `POST` | `/api/eval/run` | Run the golden dataset |
| `GET` | `/api/eval/latest` | Latest evaluation report |

Example query:

```bash
curl -s http://localhost:8000/api/query \
  -H 'content-type: application/json' \
  -d '{"query":"How often must Helios API keys be rotated?","k":5}'
```

Each retrieved chunk includes `bm25_score`, `vector_score`, and `rrf_score`.

## Evaluation CLI

```bash
python -m rag_eval_engine.eval --fail-under \
  --min-recall 0.75 --min-mrr 0.60 --min-ndcg 0.70 --min-groundedness 0.70
```

The CLI prints a Markdown summary and JSON payload, writes `reports/eval-latest.md` and `reports/eval-latest.json`, and exits `1` when `--fail-under` is set and a threshold is missed. The same runner is available as `rag-eval`.

## Tests

```bash
ruff check .
ruff format --check .
pytest
python -m rag_eval_engine.eval --fail-under --min-recall 0.75 --min-mrr 0.60 --min-groundedness 0.70
```

The suite covers chunking, BM25, RRF, hybrid ranking, citation verification, API routes, SSE streaming, metric math, and the eval regression gate. Tests are deterministic and do not call external model APIs.

## Project layout

```
src/rag_eval_engine/   FastAPI app, retrieval, generation, eval harness
data/sample_docs/      Curated Helios knowledge base
evals/golden_dataset.jsonl
migrations/001_init.sql
docker-compose.yml
.github/workflows/ci.yml
```

## License

MIT
