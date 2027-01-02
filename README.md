# RAG Eval Engine

[![CI](https://github.com/ctbtwyk9wt-jpg/rag-eval-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ctbtwyk9wt-jpg/rag-eval-engine/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)
![pgvector](https://img.shields.io/badge/pgvector-pg16-336791.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

Production-style retrieval-augmented generation service with hybrid search, grounded citations, and an automated evaluation harness that fails CI when quality regresses.

The default path needs no API keys and no downloads: an in-memory store, a deterministic hashing embedder, and an extractive generator make local demo, tests, and the eval gate fully reproducible. It matches words, not meaning. **For answers you can rely on, run it [with a small open LLM](#best-answers-a-local-llm)**, which also needs no API key. PostgreSQL + `pgvector` and OpenAI-compatible APIs are supported too.

## Architecture

```mermaid
flowchart LR
    ingest[Ingestion and chunking] --> store[(Memory or PostgreSQL + pgvector)]
    query[Query] --> split[Fix typos, split double questions]
    split --> hybrid[Hybrid retrieval]
    store --> hybrid
    hybrid -. no passage fits .-> rephrase[LLM rephrases the question]
    rephrase -.-> hybrid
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

1. Documents are parsed from Markdown, plain text, or JSON, chunked with overlap, and upserted by content hash. A line such as `Status: superseded` near the top, or `"outdated": true` in the metadata, marks a document as no longer in force.
2. A double question is split, and each half is searched for on its own. Retrieval scores every candidate, title included, with Okapi BM25 over word stems and with cosine similarity, then fuses the ranked lists with weighted RRF (`k = 60`). With local models, a cross-encoder reorders the best 20. Superseded documents take part only in questions about the past.
3. With an LLM, a question that no passage seems to answer is searched for again in other words. The LLM sees the titles of the closest documents and writes up to three searches, such as "Account lockout policy" for "My guess at the login number was wrong five times". Passages found for them and for the question as it was asked take turns, so a bad guess cannot do much harm.
4. Generation emits inline citations (`[1]`, `[2]`) and a post-check flags hallucinated citation indices. When the passages hold no answer, the reply says so and quotes the closest ones.
5. The eval harness scores retrieval against quoted evidence, correct answers, refusals, groundedness, and latency.

## Evaluation

100 questions over 28 documents of a made-up company, `K = 5` of 38 chunks. A passage counts only if it contains the quote that answers the question. An answer counts only if it states the right value and not a competing one. 20 of the questions have no answer in the documents, and the right reply is to say so.

| | First version | Default, no downloads | With local models | With local models and an LLM |
| --- | ---: | ---: | ---: | ---: |
| Needed passage found | 75% | 78% | 85% | **95%** |
| Correct answers | 49% | 41% | 55% | **90%** |
| Says so when there is no answer | 0 of 20 | 18 of 20 | 15 of 20 | **17 of 20** |
| Wrong or made-up replies | 61% | 9% | 11% | **6%** |

- **Default** matches words and copies sentences. It is instant, and it is what CI runs.
- **Local models** (`EMBEDDING_PROVIDER=local`) are two small open models on the CPU, 175 MB in total: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) finds passages by meaning, and [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) reads the question together with each candidate. A reply takes about half a second on 4 cores.
- **The LLM** is [Qwen3.5-4B](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) (Apache 2.0, a 3 GB download) in Ollama. On 4 CPU cores without a GPU a reply takes about 14 seconds, or about 20 when the question is rephrased first. Its answers are saved in `evals/llm_answers.jsonl`, and a test scores them again.

| Question type | Questions | Default: found | Default: correct | Local: found | Local: correct | LLM: correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lookup: uses the words of the document | 20 | 100% | 95% | 100% | 95% | 100% |
| Noisy: typos and chat shorthand | 10 | 80% | 30% | 90% | 60% | 90% |
| Multi: needs two passages | 15 | 100% | 40% | 100% | 60% | 93% |
| Conflict: an old policy or a sister product says otherwise | 15 | 100% | 33% | 100% | 67% | 100% |
| Paraphrase: same meaning, other words | 20 | 20% | 0% | 45% | 0% | 70% |

### What still fails

- **Paraphrases that share no word with the document.** Rephrasing doubled the LLM's score on them, from 35% to 70%, but 30% still fail. In 4 of its 8 misses on the whole test the needed passage was not among the five it was given. Without the LLM no paraphrase gets a confident answer.
- **Seeing more, the LLM declines a little less.** It answered 3 of the 20 questions that have no answer, up from 1. Asked for the phone number of enterprise support, it says that the plan includes phone support at any hour.
- **Default mode is careful rather than clever.** It gives fewer confident right answers than it did before the last change, 41% instead of 48%, and far fewer wrong ones, 9% instead of 22%. The right sentence is shown, sure or not, for 56% of the questions. `ANSWER_MIN_CONFIDENCE=0.5` makes it bolder.
- **One of the LLM's answers counts as wrong but is right**: "250,000 chunks" where the document says 250000. The scoring is left strict.
- **Questions must be in the language of the documents.** Russian questions find Russian documents, and English ones English, but not each other.

An unsure reply starts with "I could not find a clear answer in the documents" and quotes the closest passages, so the reader can judge.

### A public benchmark

`python evals/scifact.py --local` ranks 5,183 abstracts for the 300 claims of [SciFact](https://github.com/allenai/scifact), the split used by BEIR.

| Retriever | nDCG@10 | 95% CI | Recall@100 |
| --- | ---: | --- | ---: |
| BM25 | 0.692 | 0.649–0.735 | 0.918 |
| Hashing vectors | 0.342 | 0.296–0.390 | 0.663 |
| Hybrid, default | 0.678 | 0.636–0.721 | 0.916 |
| Local vectors | 0.645 | 0.598–0.691 | 0.925 |
| Hybrid, local | 0.716 | 0.672–0.759 | 0.955 |
| Hybrid, local, with the reader | 0.700 | 0.655–0.743 | 0.955 |

[BEIR](https://arxiv.org/abs/2104.08663) reports 0.665 for BM25. Ours scored 0.664 until it began to treat the forms of a word as one word. The hashing embedder sees spelling, not meaning. At equal weight it pulled the hybrid down to 0.523; it now gets a tenth of the say. With real vectors the hybrid moves ahead of BM25, though the intervals overlap. The reader, trained on web searches, does not help on scientific claims.

### How the settings were chosen

Fusion weights come from SciFact's training claims. The refusal bars, the rules for picking sentences, and the LLM's prompt come from 165 separate questions in `evals/dev_dataset.jsonl`, which share no facts with the test. `python evals/tune_refusal.py` prints the trade-off.

How often the test was used, since every look at it makes its numbers a little less honest:

- **The LLM answered the test twice**, before and after it began to rephrase questions: 79% and 90% correct. The first run showed that paraphrases were the weak spot. How to fix them was settled on the tuning questions, 45 of them written for this, where the needed passage is now found for 95% instead of 87%. After the second run only the look of some replies changed: they ended with the marker that the LLM uses to say it has no answer.
- **The default mode was run several times.** An early run, tuned on 92 questions, scored 42% there against 54% on the tuning questions. It had learned the tuning questions by heart. 28 fresh tuning questions then showed why it was too sure of itself: it joined halves of answers from unrelated documents.
- **The local models were run once** after the same changes, and twice for an earlier version.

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

The questions and documents were committed before the first run, and none was changed after it. Still, both come from the same author, in English, about one fictional company. Refusals are recognised by wording, which has been checked against one real LLM only. Hosted embedders and LLMs have not been scored.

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

### Best answers: a local LLM

Install [Ollama](https://ollama.com/download), then:

```bash
ollama pull huggingface.co/ggml-org/Qwen3.5-4B-GGUF:Q4_K_M
pip install -e ".[dev,local]"
EMBEDDING_PROVIDER=local LLM_PROVIDER=ollama uvicorn rag_eval_engine.api.app:app --port 8000
```

The first start also downloads the two retrieval models to `~/.cache/rag-eval-engine` and checks their SHA-256. Another model from Ollama can be set with `OLLAMA_CHAT_MODEL`; the numbers above hold only for this one. Without `LLM_PROVIDER` the same command runs the "With local models" column.

After changing the embedding provider, stored documents are embedded again on the next ingest.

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

The suite covers chunking, word forms and typos, superseded documents, double questions, BM25, RRF, hybrid ranking, citation verification, API routes, SSE streaming, metric math, the evidence behind every golden question, the eval regression gate, and the numbers in this README. Tests are deterministic and do not call external model APIs. Set `TEST_DATABASE_URL` to also test against a PostgreSQL with pgvector; CI does.

## Project layout

```
src/rag_eval_engine/   FastAPI app, retrieval, generation, eval harness
data/sample_docs/      Curated Helios knowledge base
evals/golden_dataset.jsonl
evals/dev_dataset.jsonl    Questions for tuning, never for reporting
evals/tune_refusal.py  Chooses when to refuse
evals/llm.py           Answers the test questions with a real LLM
evals/llm_answers.jsonl    What it answered
evals/scifact.py       Public benchmark, downloaded on first run
migrations/001_init.sql
docker-compose.yml
.github/workflows/ci.yml
```

## License

MIT
