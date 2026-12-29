# Metrics and health

**What it is**: two addresses for the person running the app. `/stats` shows response times, cache hits and embedding work. `/health` shows whether PostgreSQL and Redis are up.

**How to reach it**: `uvicorn app.main:app` ([setup](README.md#starting-the-app)), then `GET http://localhost:8000/stats` and `GET http://localhost:8000/health`.

**How to use it**: `curl -s localhost:8000/stats` and `curl -s localhost:8000/health`. Neither takes parameters.

**How to check it works**

- `/health` answers 200 with `{"status":"ok","database":"up","redis":"up"}`. With Redis unreachable it answers 503 with `"status":"degraded"` and `"redis":"down"`.
- Read `/stats`, run one search, read it again: `request_latency.sample_count` went up by 1.

**Names to drive it**, all in `/stats`

- `request_latency`: `sample_count`, `window_size` (1000), `p95_ms` (95% of requests were at least this fast)
- `search_cache`: `hits`, `misses`, `hit_rate`
- `embeddings`: `calls`, `texts`, `total_time_ms`

**Known limits**

- Requests to `/stats` are not counted. Requests to `/health` are.
- Each server process keeps its own numbers. A search on one server did not change the numbers of another.
- Not checked: `/health` with PostgreSQL down, more than 1,000 requests, and several workers in one server.
