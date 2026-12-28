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
4. The eval harness scores retrieval against quoted evidence, correct answers, refusals, groundedness, and latency.

## Evaluation

100 questions over 28 documents of a made-up company, `K = 5` of 38 chunks, default configuration (in-memory store, hashing embedder, extractive generator). A chunk counts only if it contains the quote that answers the question. An answer counts only if it states the right value and not a competing one.

| Question type | Questions | Recall@5 | MRR | Answers correct |
| --- | ---: | ---: | ---: | ---: |
| Lookup: uses the words of the document | 20 | 1.00 | 0.95 | 100% |
| Conflict: an old policy or a sister product says otherwise | 15 | 1.00 | 0.75 | 53% |
| Multi: needs two passages | 15 | 0.80 | 0.96 | 33% |
| Noisy: typos and chat shorthand | 10 | 0.80 | 0.80 | 60% |
| Paraphrase: same meaning, other words | 20 | 0.25 | 0.12 | 0% |
| **All answerable** (95% CI) | **80** | **0.75** (0.66–0.84) | **0.69** (0.60–0.78) | **49%** (38–60%) |

On 20 more questions the documents hold no answer, and the right reply is to say so. The default generator refuses **0 of 20**.

### What this shows

- **It matches words, not meaning.** Ask how often keys "must be rotated" and it is right. Ask how often to "swap out our access credentials" and it is lost.
- **It never says "I don't know".** Asked who won the 2022 World Cup, it replies "Frankfurt and Singapore can be chosen when the workspace is created" and cites a source.
- **Groundedness of 1.00 proves nothing here.** The extractive generator copies sentences from the context, so it is always grounded, including in the World Cup answer.
- **The hybrid does not beat plain BM25 with the default embedder.** Recall is 0.75 against 0.78 here, which is within noise. On a public benchmark the gap is clear.

### A public benchmark

`python evals/scifact.py` ranks 5,183 abstracts for the 300 claims of [SciFact](https://github.com/allenai/scifact), the split used by BEIR.

| Retriever | nDCG@10 | 95% CI | Recall@100 |
| --- | ---: | --- | ---: |
| BM25 | 0.664 | 0.617–0.710 | 0.886 |
| Hashing vectors | 0.342 | 0.296–0.391 | 0.663 |
| Hybrid (RRF) | 0.523 | 0.475–0.571 | 0.887 |

[BEIR](https://arxiv.org/abs/2104.08663) reports 0.665 for BM25, so the lexical half works as it should. The hashing embedder is there to run without keys or downloads. It knows nothing about meaning, and fusing it in at equal weight pulls good results down. Use a real embedding model in production; the hosted ones have not been scored yet.

### Why an earlier version reported 1.0000 everywhere

The first 20 questions, now the "Lookup" row, were the whole test. They shared 80% of their content words with the documents, any chunk of the right file counted as a hit, and 5 of only 22 chunks were returned. To compare the gates, the system was broken in five ways:

| Breakage | Old gate | New gate |
| --- | --- | --- |
| BM25 returns zeros | caught | caught |
| BM25 ignores how rare a word is | missed | caught |
| The generator ignores the question | missed | caught |
| Only one chunk is returned | missed | caught |
| The tokenizer drops digits | missed | caught |

The new gate missed the second one at first. The default configuration is deterministic, so the thresholds now sit less than one question below its scores.

### Limits

The new questions and documents were committed before the first run, and none was changed after it. Still, both come from the same author, in English, about one fictional company. Refusals are recognised by wording, which will need checking against a real LLM.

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
python -m rag_eval_engine.eval --fail-under
```

Thresholds come from `EVAL_MIN_*` in the environment (defaults in `settings.py`) or from flags such as `--min-recall 0.74`. A question in `evals/golden_dataset.jsonl` looks like this:

```json
{"id": "c01", "category": "conflict", "query": "How often do API keys have to be rotated today?",
 "evidence": [{"authentication.md": "rotated every 90 days"}],
 "must_include": ["90 days"], "must_exclude": ["180 days"]}
```

The CLI prints a Markdown summary and JSON payload, writes `reports/eval-latest.md` and `reports/eval-latest.json`, and exits `1` when `--fail-under` is set and a threshold is missed. The same runner is available as `rag-eval`.

## Tests

```bash
ruff check .
ruff format --check .
pytest
python -m rag_eval_engine.eval --fail-under
```

The suite covers chunking, BM25, RRF, hybrid ranking, citation verification, API routes, SSE streaming, metric math, the evidence behind every golden question, the eval regression gate, and the numbers in this README. Tests are deterministic and do not call external model APIs.

## Project layout

```
src/rag_eval_engine/   FastAPI app, retrieval, generation, eval harness
data/sample_docs/      Curated Helios knowledge base
evals/golden_dataset.jsonl
evals/scifact.py       Public benchmark, downloaded on first run
migrations/001_init.sql
docker-compose.yml
.github/workflows/ci.yml
```

## License

MIT
