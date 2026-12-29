# Hybrid search

**What it is**: runs keyword and semantic search together and merges the two rankings. This is the default search.

**How to reach it**: `uvicorn app.main:app` ([setup](README.md#starting-the-app)), then `GET http://localhost:8000/search`.

**How to use it**: `curl -s 'localhost:8000/search?q=vector+indexes&limit=5'`. Leave `mode` out or send `mode=hybrid`. `limit` is 1 to 50, default 10.

**How to check it works**: add a document titled `PostgreSQL indexing` with the content "PostgreSQL supports GIN indexes for full-text search. The pgvector extension adds vector similarity with HNSW indexes." to an index without similar texts. Run the search above. The answer has `"mode":"hybrid"` and that document first, with a score of 0.0328: first in both rankings, 1/61 + 1/61.

**Names to drive it**

- `GET /search` with `q`, `mode=hybrid`, `limit`; the response is the same as in [keyword search](keyword-search.md)

**Known limits**

- Scores show position in the two rankings, not how good a match is. Do not compare them with scores from other modes.
- It can return unrelated texts, because the semantic half always returns the nearest ones.
- With the default setup the semantic half only compares shared words. See [semantic search](semantic-search.md).
- Scores change when [reranking](reranking.md) is on.
