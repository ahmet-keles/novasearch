# SciFact results

Written by `python -m benchmarks.scifact`.

| Mode | nDCG@10 | Recall@50 | Questions with no result |
|---|---|---|---|
| keyword | 0.057 | 0.058 | 281 of 300 |
| semantic | 0.642 | 0.868 | 0 of 300 |
| hybrid | 0.650 | 0.868 | 0 of 300 |
| hybrid + rerank | 0.693 | 0.868 | 0 of 300 |

- Dataset: BeIR/scifact@984eed82, BeIR/scifact-qrels@2938d17d (test)
- Size: 5183 documents, 7727 chunks, 300 questions
- Embedding model: sentence-transformers/all-MiniLM-L6-v2, files d1395466
- Rerank model: Xenova/ms-marco-MiniLM-L-6-v2, files a0914435
- Model runtime: fastembed 0.10.0
- Chunking: 200 words, 40 overlap
- Candidates per retriever: 50
- Results per search: 50 chunks, combined into documents
