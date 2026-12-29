# Feature map

One file per feature, written from the user's side. It tells an agent what the feature is, how to reach it and how to check it, so the agent does not have to search the code first.

A feature file says how to use a feature, not how it is built. Read the code for that.

## One file per feature

`docs/features/<feature>.md`, under 40 lines, with these parts:

- **What it is**: one or two sentences in the user's words, and other names people use for it.
- **How to reach it**: the start command, then the address, page, menu or command.
- **How to use it**: the main steps, with the exact buttons, fields, endpoints or commands.
- **How to check it works**: one step from the outside and the result you must see. Name the script if a `scripts/verify*.sh` covers it.
- **Names to drive it**: element ids or labels, endpoint paths, table or topic names that a check needs.
- **Known limits**: what it does not do.

## Features

Add a row for each feature.

| Feature | File | In one line |
|---|---|---|
| Adding documents | [adding-documents.md](adding-documents.md) | Store a text so it can be searched, and read it back |
| Keyword search | [keyword-search.md](keyword-search.md) | Find texts by their words, phrases and titles |
| Semantic search | [semantic-search.md](semantic-search.md) | Find texts with a similar meaning |
| Hybrid search | [hybrid-search.md](hybrid-search.md) | Both searches merged; the default |
| Reranking | [reranking.md](reranking.md) | Optional second model that reorders hybrid results |
| Response cache | [response-cache.md](response-cache.md) | Repeated searches are answered from Redis for 30 seconds |
| Metrics and health | [metrics.md](metrics.md) | Response times, cache hits and whether the stores are up |
| SciFact benchmark | [scifact-benchmark.md](scifact-benchmark.md) | Score the search quality of every mode |

## Starting the app

```bash
docker compose up -d --wait          # PostgreSQL on 5442, Redis on 6389
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app                 # http://localhost:8000
```

To keep your own data out of a check, create a second database and set `NOVA_DATABASE_URL` for both `alembic` and `uvicorn`. These files were checked that way, with small test documents. Not checked: `docker compose up`, `venv` and `pip install`, because existing containers and an installed environment were used.

## Keeping it true

- Change a feature's file in the same pull request that changes how the feature is reached or used.
- Write only what you saw in the running app. Mark anything you did not try as "not checked".
- No secrets, passwords or private notes. This folder is public when the repository is.
