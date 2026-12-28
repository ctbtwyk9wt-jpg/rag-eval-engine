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
2. Retrieval scores every candidate with Okapi BM25 and cosine similarity, then fuses the ranked lists with weighted RRF (`k = 60`). With local models, a cross-encoder reorders the best 20.
3. Generation emits inline citations (`[1]`, `[2]`) and a post-check flags hallucinated citation indices. When confidence is low, the reply says so.
4. The eval harness scores retrieval against quoted evidence, correct answers, refusals, groundedness, and latency.

## Evaluation

100 questions over 28 documents of a made-up company, `K = 5` of 38 chunks. A passage counts only if it contains the quote that answers the question. An answer counts only if it states the right value and not a competing one. 20 of the questions have no answer in the documents, and the right reply is to say so.

| | First version | Default, no downloads | With local models |
| --- | ---: | ---: | ---: |
| Needed passage found | 75% | 78% | **84%** |
| Correct answers | 49% | 48% | **51%** |
| Says so when there is no answer | 0 of 20 | 10 of 20 | **16 of 20** |
| Wrong or made-up replies | 61% | 22% | **15%** |

The gain is in trust, not in the number of correct answers: with 80 answerable questions, 48%, 49%, and 51% are the same result (the 95% interval of the last one is 40–62%).

`EMBEDDING_PROVIDER=local` runs two small open models on the CPU, 175 MB in total: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) finds passages by meaning, and [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) reads the question together with each candidate. A reply takes about 0.5 s on 4 cores instead of 10 ms.

| Question type | Questions | Default: found | Default: correct | Local: found | Local: correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lookup: uses the words of the document | 20 | 100% | 95% | 100% | 95% |
| Noisy: typos and chat shorthand | 10 | 80% | 50% | 90% | 70% |
| Multi: needs two passages | 15 | 97% | 47% | 100% | 53% |
| Conflict: an old policy or a sister product says otherwise | 15 | 100% | 47% | 100% | 47% |
| Paraphrase: same meaning, other words | 20 | 25% | 0% | 40% | 0% |

### What still fails

- **Paraphrases.** "How frequently do we have to swap out our access credentials?" still gets no confident answer. To models this small, such a question looks the same as one the documents cannot answer, so the system refuses both. It used to answer with something unrelated.
- **Old against new.** Asked how often keys are rotated today, it quotes the current 90 days and the superseded 180 days side by side. That counts as wrong. Nothing in the pipeline knows that a document has been replaced.
- **Groundedness is 1.00 in every configuration** and proves nothing here: the generator copies sentences, so even a wrong answer is grounded.

An unsure reply starts with "I could not find a clear answer in the documents" and quotes the closest passages, so the reader can judge.

### A public benchmark

`python evals/scifact.py --local` ranks 5,183 abstracts for the 300 claims of [SciFact](https://github.com/allenai/scifact), the split used by BEIR.

| Retriever | nDCG@10 | 95% CI | Recall@100 |
| --- | ---: | --- | ---: |
| BM25 | 0.664 | 0.617–0.710 | 0.886 |
| Hashing vectors | 0.342 | 0.296–0.391 | 0.663 |
| Hybrid, default | 0.642 | 0.596–0.686 | 0.886 |
| Local vectors | 0.645 | 0.598–0.691 | 0.925 |
| Hybrid, local | 0.689 | 0.644–0.731 | 0.958 |
| Hybrid, local, with the reader | 0.691 | 0.646–0.734 | 0.958 |

[BEIR](https://arxiv.org/abs/2104.08663) reports 0.665 for BM25, so the lexical half works as it should. The hashing embedder sees spelling, not meaning. At equal weight it pulled the hybrid down to 0.523; it now gets a tenth of the say. With real vectors the hybrid moves ahead of BM25, though the intervals overlap. The reader, trained on web searches, adds nothing on scientific claims.

### How the settings were chosen

Fusion weights come from SciFact's training claims. The refusal bars and the rules for picking sentences come from 92 separate questions in `evals/dev_dataset.jsonl`, which share no facts with the test. `python evals/tune_refusal.py` prints the trade-off.

The test was run twice with the local models. The first run gave 82% found, 43% correct, 13 of 20 refusals, and 27% wrong replies, and it exposed a gap: the tuning set had only 2 questions that need two passages. After adding more and the reader model, the second run gave the numbers above. On the tuning questions the result was better, 59% correct and 88% refused, which is why they are not the headline.

### Why an earlier version reported 1.0000 everywhere

The first 20 questions, now the "Lookup" row, were the whole test. They shared 80% of their content words with the documents, any chunk of the right file counted as a hit, and 5 of only 22 chunks were returned. To compare the gates, the system was broken in five ways:

| Breakage | Old gate | New gate |
| --- | --- | --- |
| BM25 returns zeros | caught | caught |
| BM25 ignores how rare a word is | missed | caught |
| The generator ignores the question | missed | caught |
| Only one chunk is returned | missed | caught |
| The tokenizer drops digits | missed | caught |

The new gate missed the second one at first. The default configuration is deterministic, so the thresholds sit less than one question below its scores.

### Limits

The questions and documents were committed before the first run, and none was changed after it. Still, both come from the same author, in English, about one fictional company. Refusals are recognised by wording, which will need checking against a real LLM. Hosted embedders and LLMs have not been scored.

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

### Local models

```bash
pip install -e ".[dev,local]"
EMBEDDING_PROVIDER=local uvicorn rag_eval_engine.api.app:app --port 8000
```

The first start downloads both models to `~/.cache/rag-eval-engine` and checks their SHA-256. After changing the provider, stored documents are embedded again on the next ingest.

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

Thresholds come from `EVAL_MIN_*` in the environment (defaults in `settings.py`) or from flags such as `--min-recall 0.77`. A question in `evals/golden_dataset.jsonl` looks like this:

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
evals/dev_dataset.jsonl    Questions for tuning, never for reporting
evals/tune_refusal.py  Chooses when to refuse
evals/scifact.py       Public benchmark, downloaded on first run
migrations/001_init.sql
docker-compose.yml
.github/workflows/ci.yml
```

## License

MIT
