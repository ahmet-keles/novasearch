# Reranking

**What it is**: a second model reads the query and each hybrid result together, and reorders them. Also called cross-encoder reranking. Off by default.

**How to reach it**: turn it on when starting the app ([setup](README.md#starting-the-app)):

```bash
pip install -e ".[dev,rerank]"
NOVA_RERANK_ENABLED=true uvicorn app.main:app
```

Then use [hybrid search](hybrid-search.md): `GET http://localhost:8000/search`.

**How to use it**: search as usual. There is no request parameter for it.

**How to check it works**: with the `PostgreSQL indexing` document from [hybrid search](hybrid-search.md) and some unrelated ones, run `curl -s 'localhost:8000/search?q=vector+indexes'` with reranking off and on. Off, its score was 0.0328. On, it was 1.30 and the unrelated ones were about -11.

**Names to drive it**

- `NOVA_RERANK_ENABLED` (`true` or `false`), `NOVA_RERANK_MODEL` (default `Xenova/ms-marco-MiniLM-L-6-v2`)
- Cache keys contain `hybrid:rerank:<model>`

**Known limits**

- It changes hybrid search only. Semantic scores stayed ordinary similarities with it on.
- Scores can be negative and have no fixed range.
- The model is downloaded on the first hybrid search, so that search is slow.
- It was checked together with `NOVA_EMBEDDING_PROVIDER=model`. Not checked: with the default embeddings, or with another rerank model.
