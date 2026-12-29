# NovaSearch

A hybrid search engine: PostgreSQL full-text search and pgvector semantic
search behind one FastAPI service, fused with Reciprocal Rank Fusion.

## The problem

Keyword search and semantic search fail in opposite ways. Full-text search
nails exact terms — identifiers, product names, error codes — but misses
paraphrases; vector search catches related wording but can rank a fuzzy
match above an exact one. Production search engines therefore run both and
merge the results. NovaSearch is a small, testable implementation of that
pattern on boring, reliable infrastructure: one PostgreSQL database serves
both retrievers, so there is no separate search cluster to operate or keep
in sync.

## Architecture

```
                 ┌──────────────────────────────┐
  POST /documents│           FastAPI            │ GET /search?q=…&mode=…
  ───────────────►  chunking → embedding        ◄───────────────────────
                 │  ingestion   search   cache  │
                 └───────┬──────────┬───────────┘
                         │          │
              ┌──────────▼──┐   ┌───▼───────┐
              │ PostgreSQL  │   │   Redis   │
              │  + pgvector │   │ (response │
              │             │   │   cache)  │
              │ documents   │   └───────────┘
              │ chunks      │
              │  ├ tsvector ── GIN index (keyword)
              │  └ vector(384) ── HNSW index (semantic)
              └─────────────┘
```

**Ingestion** (`POST /documents`): the document is split by deterministic
word-window chunking (fixed window and overlap over normalized whitespace —
identical input always produces identical chunks), each chunk is embedded
together with the document's title, and document plus chunks are written in a single transaction. A `tsvector`
is a stored generated column over the chunk's text and its copy of the title,
so the keyword index can never drift from them. Only chunks with indexable tokens (lowercase alphanumerics —
one shared tokenizer defines this for embedding, ingestion, and query
validation) are stored: a punctuation-only window would embed to a zero
vector that cosine distance cannot rank, so it is dropped, and a document
with no indexable tokens at all is rejected with 422. Search queries
without indexable tokens are likewise rejected with 422 in every mode
rather than pretending they are searchable.

**Search** (`GET /search`) has three modes:

- `keyword` — PostgreSQL full-text search over title and text (ranked by
  `ts_rank`, GIN-indexed). Any word of the query can match, as in
  [Elasticsearch's match query](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/query-dsl-match-query.html),
  and chunks containing more of the words tend to rank higher. A
  `"quoted phrase"` is required, `-word` is excluded, and `or` separates
  alternatives.
- `semantic` — pgvector cosine nearest-neighbour over chunk embeddings
  (HNSW-indexed). In the [SciFact benchmark](#search-quality) the query plan
  used the index. An HNSW scan returns at most `hnsw.ef_search` chunks (40 by
  default), so each search raises that to the number it needs.
- `hybrid` (default) — both retrievers each contribute a candidate pool,
  merged with **Reciprocal Rank Fusion**: a chunk's score is
  `Σ 1 / (60 + rank)` across the rankings that contain it. RRF operates on
  ranks, not raw scores, so cosine similarity and `ts_rank` never need to
  be calibrated against each other. An optional cross-encoder can rescore
  and reorder fused candidates before the requested result limit is applied.

**Embeddings** are behind a small `EmbeddingProvider` interface with two
implementations, selected by `NOVA_EMBEDDING_PROVIDER`:

- `hashing` (default) — a deterministic **feature-hashing bag-of-words
  baseline** (BLAKE2b bucket + sign per token, L2-normalized): no model
  download, no network, hermetic tests. It is *not* a semantic model —
  texts score as similar when they share vocabulary.
- `model` — a real **sentence-transformer model**
  (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim by default) served on
  CPU via ONNX (`fastembed`), installed with the optional `[model]` extra
  and downloaded once on first use. This is what makes paraphrases match
  without shared vocabulary. A smoke test on 6 documents and 4 questions
  (`tests/fixtures/semantic_eval.json`) checks that it works at all and that
  the hashing baseline *cannot* solve them; it is too small to measure
  quality, which is what the [SciFact benchmark](#search-quality) is for.

Both embed in batches and both must match the pgvector schema: the
application validates the provider's measured output dimension against the
live `chunks.embedding` column at startup and refuses to start on a
mismatch. Embeddings are provider-specific — one deployment has one
embedding space, and switching it requires a migration plus re-ingestion
(migration `0003`, which moved the schema to 384 dimensions, is exactly
that).

Migration `0005` made titles searchable. It copies titles to stored chunks, so
keyword search finds old documents by title straight away, and leaves their
embeddings alone. Semantic search uses the title only for documents ingested
after that migration.

Dimensions alone don't make vectors comparable: both providers produce
384-dim vectors, yet a hashing vector and a MiniLM vector belong to
unrelated spaces, so a bare provider switch against a populated index
would silently return invalid rankings. PostgreSQL therefore also stores
the **identity of the active embedding space** (provider type, model
name, dimension — the single-row `embedding_space` table). An empty index
starts unclaimed and adopts the configured provider on its first ingest;
the claim is verified under a row lock in the same transaction as every
chunk write, so documents added through the application cannot mix two
spaces, even across replicas, and startup refuses to boot when the stored
space differs from the configured provider's. Two gaps remain: PostgreSQL
itself does not reject vectors written by other means, and searches do not
repeat the check, so a server started on an empty index keeps answering
after another server claims that index with a different model. Changing the space of a populated index takes a migration
that clears the chunks and resets the claim (re-ingestion follows); there
is deliberately no online re-indexing yet.

**Caching**: search responses are cached in Redis with a short TTL, under
keys that embed an **invalidation epoch owned by PostgreSQL** (the
single-row `cache_epoch` table). Ingestion increments the epoch *in the
same transaction* as the document write, so invalidation commits
atomically with the data and can never be lost. Each search reads the
epoch once and uses it for both its cache lookup and its cache write, so a
search racing an ingestion can only write under the already-retired epoch —
stale results can never surface under the new one. Redis is purely a
disposable cache, never the source of truth: if it is down, ingestion and
(uncached) search keep working and only `/health` reports the outage — and
because the epoch lives in PostgreSQL, entries left in Redis from before
an outage stay unreachable after it recovers, expiring via their TTL.

## What it can and cannot do

Implemented and tested: document ingestion, deterministic chunking,
embedding storage in pgvector, model-backed semantic embeddings
(all-MiniLM-L6-v2 via ONNX) with configurable provider selection, startup
dimension validation, and a persisted embedding-space identity guard
(ingestion refuses to mix embeddings from two providers),
keyword / semantic / hybrid search,
a paraphrase smoke test and a SciFact relevance benchmark, Redis response caching with
write invalidation, health checks, process-local `/stats` metrics for rolling
request-latency p95, search-cache hit rate, and embedding call/time totals,
optional hybrid cross-encoder reranking, Alembic migrations, CI (one job on
the hashing baseline, one running the full suite on model embeddings). The
real reranker is tested in CI on semantic results only; hybrid search with
reranking is covered by tests with a stand-in model and by the benchmark,
which CI does not run.

Not implemented (see roadmap — the API will not pretend otherwise): answer
generation / RAG, embedding versioning / online re-indexing, authentication,
document updates and deletion, pagination, distributed metrics aggregation,
and tracing.

## Local setup

Requirements: Python 3.11+, Docker.

```bash
docker compose up -d --wait          # PostgreSQL (pgvector) on :5442, Redis on :6389

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"              # add ",model" for the sentence-transformer provider

alembic upgrade head                 # create the schema
uvicorn app.main:app --reload        # serve on :8000
```

To search with real semantic embeddings, install the extra and select the
provider (the model, ~90 MB, downloads once on first use):

```bash
pip install -e ".[dev,model]"
NOVA_EMBEDDING_PROVIDER=model uvicorn app.main:app --reload
```

Cross-encoder reranking is separately optional and applies to hybrid search
after RRF. Install the `[rerank]` extra and opt in with the environment flag;
the cross-encoder model downloads on first use:

```bash
pip install -e ".[dev,rerank]"
NOVA_RERANK_ENABLED=true uvicorn app.main:app --reload
```

`NOVA_RERANK_MODEL` selects the FastEmbed cross-encoder (default
`Xenova/ms-marco-MiniLM-L-6-v2`). The reranker scores the fused candidate
pool and returns its scores in the API's `score` field. Search-cache keys
include the enabled reranker model so differently ranked results cannot collide.

Configuration comes from `NOVA_`-prefixed environment variables (or a
`.env` file — see `.env.example`); the defaults match the compose ports.

## API examples

```bash
# Ingest a document
curl -s -X POST localhost:8000/documents \
  -H 'content-type: application/json' \
  -d '{
        "title": "PostgreSQL indexing",
        "content": "PostgreSQL supports GIN indexes for full-text search. The pgvector extension adds vector similarity with HNSW indexes.",
        "metadata": {"source": "docs"}
      }'
# → {"id": "…", "chunk_count": 1}

# Hybrid search (default mode)
curl -s 'localhost:8000/search?q=vector+indexes&limit=5'

# Explicit modes
curl -s 'localhost:8000/search?q=vector+indexes&mode=semantic'
curl -s 'localhost:8000/search?q=vector+indexes&mode=keyword'

# Read a document back
curl -s localhost:8000/documents/<id>

# Health (503 + "degraded" if PostgreSQL or Redis is down)
curl -s localhost:8000/health
# → {"status": "ok", "database": "up", "redis": "up"}

# Process-local operational metrics
curl -s localhost:8000/stats
# → request latency p95, search-cache hit rate, and embedding calls/time
```

`/stats` reports a rolling p95 over the latest 1,000 completed HTTP requests
(excluding `/stats` polling itself), search-cache hits and misses since process
start, and embedding call/text counts plus cumulative embedding time. These
values are in-memory and reset on restart; multiple API workers do not share
or aggregate their measurements.

Interactive API docs: `localhost:8000/docs`.

## Testing

```bash
pytest -m "not integration"   # unit tests: chunking, embeddings, fusion, and reranking
pytest                        # full suite; integration tests need Docker services
ruff check .
```

Tests marked `model` exercise the sentence-transformer provider and its
retrieval quality; they skip unless the `[model]` extra is installed and
the model is available (CI's *model embeddings* job makes them mandatory
and additionally runs the entire integration suite with
`NOVA_EMBEDDING_PROVIDER=model`).
The cross-encoder check reranks semantic results for the 4 paraphrase
questions. It requires that recall@3 does not drop and that top-1 stays at
50% or more, so it can pass even when reranking lowers top-1. It skips unless the `[rerank]`
extra and model are available; CI makes this evaluation mandatory in the
model job.

Tests never use the databases you configure. Like
[Django's test runner](https://docs.djangoproject.com/en/stable/topics/testing/overview/#the-test-database),
the suite takes the configured PostgreSQL name, prefixes it with `test_`,
creates that database on the same server, and drops it afterwards, so the
database user needs permission to create databases and the name
`test_<your database>` is reserved for tests. In Redis it uses database 15,
and refuses to start if `NOVA_REDIS_URL` points there. Before deleting
anything, the tests check which database the live connection is really using
and stop if it is not their own.

Integration tests run against real PostgreSQL and Redis: they apply the
Alembic migrations, ingest documents over the HTTP API, and assert
persisted rows, generated tsvectors, embedding dimensions, ranking
behavior per mode, and cache invalidation. CI (GitHub Actions) runs lint
plus the full suite against pgvector and Redis service containers on pushes
to `main` and on pull requests targeting it.

## Search quality

Measured on [SciFact](https://huggingface.co/datasets/BeIR/scifact) from the
[BEIR benchmark](https://github.com/beir-cellar/beir) (CC BY-SA 4.0): 5,183
scientific abstracts and 300 test questions, with default settings and the
MiniLM embedding model. Higher is better; 1.0 is perfect. Settings were chosen
on SciFact's 809 separate training questions, and the test questions were
scored once afterwards.

| Mode | nDCG@10 before | nDCG@10 now | Recall@50 before | Recall@50 now | No result, before → now |
|---|---|---|---|---|---|
| keyword | 0.057 / 0.057 | **0.588** | 0.058 / 0.058 | 0.814 | 281 → 0 of 300 |
| semantic | 0.642 / 0.646 | **0.650** | 0.868 / 0.875 | 0.882 | 0 → 0 |
| hybrid (default) | 0.650 / 0.656 | **0.696** | 0.868 / 0.875 | 0.908 | 0 → 0 |
| hybrid + rerank | 0.693 / 0.696 | **0.698** | 0.868 / 0.875 | 0.908 | 0 → 0 |

"Before" is two runs of the version that required every word to match, did not
search titles, and returned at most 40 semantic results.

| Published reference | nDCG@10 |
|---|---|
| BM25 keyword search, [title and text as one field](https://github.com/castorini/anserini/blob/master/docs/reproduce/from-document-collection/beir-v1.0.0-scifact.flat.md) | 0.679 |
| BM25 keyword search, [title and text as two fields](https://github.com/castorini/anserini/blob/master/docs/reproduce/from-document-collection/beir-v1.0.0-scifact.multifield.md) | 0.665 |
| The same embedding model, [exact search](https://github.com/embeddings-benchmark/results/tree/main/results/sentence-transformers__all-MiniLM-L6-v2) | 0.645 |

What this shows:

- **Hybrid beats both of its parts**, on the test questions and on the training
  questions (0.688, against 0.604 keyword and 0.658 semantic).
- **Keyword search now works for full questions, but stays below BM25.** One
  likely reason: PostgreSQL's ranking ignores how rare a word is, and BM25
  does not.
- **Semantic search barely changed.** Its gain is within the noise.
- **Reranking no longer clearly helps here**: 0.698 with it, 0.696 without.
- Title words count the same as other words. Heavier title weights ranked worse
  on the training questions; more candidates or a higher `hnsw.ef_search` made
  no difference beyond noise there.
- pgvector builds its HNSW index with some randomness, so freshly built indexes
  score slightly differently. Treat differences of about 0.01 as noise unless
  the index is the same.
- Recall@50 looks at the documents behind at most 50 chunks, the API's limit.
- This is one dataset of scientific claims; other text may behave differently.

To repeat it (the first use downloads 2.8 MB of data to
`~/.cache/novasearch/scifact`, plus the two models if they are missing):

```bash
pip install -e ".[dev,model,rerank]"
python -m benchmarks.scifact                 # 15 to 30 minutes on an M2 laptop
python -m benchmarks.scifact --reuse-index   # score the same index again
python -m benchmarks.scifact --split train   # training questions; use these to choose settings
```

It builds a separate `bench_<your database>` database, replacing the one from
an earlier run, and writes [its report](benchmarks/results/scifact.md).

## Roadmap

1. **Embedding lifecycle** — embedding versioning and online re-indexing,
   so the embedding space can change without a destructive migration;
   hosted embedding APIs as further providers.
2. **Retrieval quality** — a second relevance dataset, rarity-aware keyword
   ranking, and configurable fusion weights.
3. **Document lifecycle** — update and delete with index and cache
   consistency, batch ingestion, pagination.
4. **RAG layer** — grounded answer generation over retrieved chunks
   (explicitly not part of this milestone).
5. **Operations** — tracing, request auth, rate limiting,
   container image for the API itself.
