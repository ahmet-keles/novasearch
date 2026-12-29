# Response cache

**What it is**: the same search asked again within 30 seconds is answered from Redis. Adding a document makes old answers unused at once.

**How to reach it**: `uvicorn app.main:app` ([setup](README.md#starting-the-app)). It is always on and works behind `GET http://localhost:8000/search`.

**How to use it**: nothing to do. Query, `mode` and `limit` must all be the same to get a cached answer.

**How to check it works**

1. Run `curl -s 'localhost:8000/search?q=zebra&mode=keyword&limit=3'` twice within 30 seconds.
2. Run `curl -s localhost:8000/stats`. `search_cache.misses` went up by 1 for the first search and `hits` by 1 for the second.
3. Add a document that contains "zebra" and search again. The new document is in the results and `misses` goes up by 1.

**Names to drive it**

- Redis keys: `novasearch:search:entry:<epoch>:<mode>:<limit>:<query>`. List them with `docker exec novasearch-redis redis-cli --scan --pattern 'novasearch:search:entry:*'`
- Table `cache_epoch`: its number goes up with each added document
- `NOVA_REDIS_URL`, `NOVA_SEARCH_CACHE_TTL_SECONDS` (default 30)

**Known limits**

- The answer itself does not say whether it came from the cache. Only `/stats` shows it.
- With Redis unreachable, searching and adding documents still work, without a cache. `/health` then answers 503.
- Not checked: a different `NOVA_SEARCH_CACHE_TTL_SECONDS`.
