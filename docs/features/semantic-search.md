# Semantic search

**What it is**: finds text with a similar meaning, even without shared words. Also called vector search. It needs the real model; the default setup only compares shared words.

**How to reach it**: use an empty database ([setup](README.md#starting-the-app)), then:

```bash
pip install -e ".[dev,model]"
NOVA_EMBEDDING_PROVIDER=model uvicorn app.main:app   # downloads the model on first use
```

Then `GET http://localhost:8000/search?mode=semantic`.

**How to use it**: `curl -s 'localhost:8000/search?mode=semantic&q=who+can+fix+my+vehicle'`. `limit` is 1 to 50, default 10.

**How to check it works**: add a document titled `Car repair` with the content "The mechanic fixed the automobile engine and replaced the brakes.", plus one or two on other subjects. Search `who can fix my vehicle`. With the model, `Car repair` came first with a score of 0.50 and the others scored below 0.03. With the default setup it scored 0 and was not first.

**Names to drive it**

- `GET /search` with `q`, `mode=semantic`, `limit`; the response is the same as in [keyword search](keyword-search.md)
- `NOVA_EMBEDDING_PROVIDER`: `hashing` (default) or `model`
- Table `embedding_space`: the model the stored documents were added with

**Known limits**

- It always returns the nearest texts, even unrelated ones. Look at the score.
- Documents added with one model cannot be searched with another: the app refuses to start and says `EmbeddingSpaceMismatch`.
- `limit=50` returned 50 results on the [benchmark](scifact-benchmark.md) data.
