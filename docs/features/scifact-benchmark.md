# SciFact benchmark

**What it is**: a command that scores every search mode on 5,183 scientific abstracts and 300 questions with known answers. Also called the relevance or search quality benchmark.

**How to reach it**: from the repository root, with PostgreSQL running ([setup](README.md#starting-the-app)). The web app is not needed.

```bash
pip install -e ".[dev,model,rerank]"
python -m benchmarks.scifact --reuse-index --output /tmp/scifact.md
```

**How to use it**

- `--reuse-index`: score the index from an earlier run. **Without it, the benchmark database is deleted and built again.**
- `--output FILE`: where to write the report. Without it, a test run writes to the committed `benchmarks/results/scifact.md`.
- `--split test` (default) or `--split train`: choose settings with `train` only.
- `--data FOLDER`: where the dataset is kept.

**How to check it works**: run the command above. It prints a table with one row for each mode. Seen on a reused index:

| Mode | nDCG@10 | Recall@50 | No result |
|---|---|---|---|
| keyword | 0.588 | 0.814 | 0 of 300 |
| semantic | 0.650 | 0.882 | 0 of 300 |
| hybrid | 0.696 | 0.908 | 0 of 300 |
| hybrid + rerank | 0.698 | 0.908 | 0 of 300 |

**Names to drive it**: database `bench_novasearch` (`bench_` plus the configured name), dataset folder `~/.cache/novasearch/scifact`.

**Known limits**

- Reranking is slow and uses several processor cores: 527 of the 545 seconds, on a busy laptop at low priority.
- Not checked: building the index from scratch, `--split train`, `--data`, and the first dataset download.
