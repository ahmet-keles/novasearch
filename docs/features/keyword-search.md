# Keyword search

**What it is**: finds text that contains the words you type, in the title or the content. Also called full-text search.

**How to reach it**: `uvicorn app.main:app` ([setup](README.md#starting-the-app)), then `GET http://localhost:8000/search?mode=keyword`.

**How to use it**: `curl -s -G localhost:8000/search -d mode=keyword --data-urlencode 'q=<query>'`

| Query | Meaning |
|---|---|
| `Which extension adds vector similarity to a database?` | any word can match; a full question works |
| `"vector similarity"` | the exact phrase is required |
| `indexes -pgvector` | leaves out texts with `pgvector` |
| `zebra or mechanic` | either side can match |
| `zebra "vector similarity"` | the phrase is required, `zebra` is optional |

`limit` is 1 to 50, default 10.

**How to check it works**: add the `Zebra handbook` document from [adding documents](adding-documents.md). Its content does not contain "zebra", only its title does. Search `q=zebra`: it is returned.

**Names to drive it**

- `GET /search` with `q`, `mode=keyword`, `limit`
- Response: `query`, `mode`, `results[]` with `chunk_id`, `document_id`, `document_title`, `chunk_index`, `content`, `score`

**Known limits**

- A query of only common words (`the of and`) returns no results.
- A query of only punctuation (`!!!`), an empty `q`, `limit=51` or an unknown `mode` answers 422.
- Word order matters inside quotes: `"similarity vector"` did not find "vector similarity".
- Not checked: languages other than English.
