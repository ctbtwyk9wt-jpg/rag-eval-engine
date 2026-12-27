# Vector search and hybrid retrieval

Helios stores chunk embeddings in PostgreSQL with the pgvector extension. The default local embedder produces 384-dimensional L2-normalized vectors. Production OpenAI-compatible embeddings use 1536 dimensions and require a matching index rebuild.

## Hybrid ranking

Retrieval combines Okapi BM25 lexical scores with cosine similarity over dense vectors. The two ranked lists are fused with Reciprocal Rank Fusion using k = 60. Each hit returns `bm25_score`, `vector_score`, and `rrf_score` so operators can inspect why a chunk ranked.

## Indexing

pgvector uses an HNSW index with cosine distance. New chunks become searchable immediately after the upsert transaction commits. Content-hash idempotency skips re-embedding when the source text has not changed.

## Chunking

Documents are split with a default chunk size of 700 characters and 120 characters of overlap. Markdown headings are preserved in chunk metadata so citations can point back to the originating section.
