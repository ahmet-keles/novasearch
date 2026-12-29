# Adding documents

**What it is**: store a text with a title so it can be searched. Also called ingestion or indexing.

**How to reach it**: `uvicorn app.main:app` ([setup](README.md#starting-the-app)), then `POST http://localhost:8000/documents`. A form to try it is at `http://localhost:8000/docs`.

**How to use it**

```bash
curl -s -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"title": "Zebra handbook", "content": "These striped animals live in herds and graze on grass.", "metadata": {"source": "docs"}}'
# 201 {"id":"<id>","chunk_count":1}
curl -s localhost:8000/documents/<id>
```

- `title`: required, 1 to 500 characters. `content`: required. `metadata`: optional object.
- Long texts are split into chunks. A 500-word text gave `"chunk_count":3`.

**How to check it works**: add the document above, then run `curl -s 'localhost:8000/search?q=zebra&mode=keyword'`. The result has `"document_title":"Zebra handbook"`.

**Names to drive it**

- `POST /documents`, `GET /documents/{id}` (returns `id`, `title`, `content`, `metadata`, `chunk_count`, `created_at`)
- Tables `documents` and `chunks`

**Known limits**

- No list, update or delete: `GET /documents` and `DELETE /documents/{id}` answer 405.
- Punctuation-only content answers 422, `content contains no indexable tokens`. An empty or missing title also answers 422.
- An unknown id answers 404, `document not found`.
- Not checked: the 500-character title limit.
