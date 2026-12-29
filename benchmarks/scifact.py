"""Score every search mode on SciFact: python -m benchmarks.scifact

Loads the dataset into bench_<configured database> on the configured
PostgreSQL server, replacing what an earlier run left there, and calls the
same search functions as the API with its largest limit.

pgvector builds its HNSW index with some randomness, so scores differ slightly
between freshly built indexes. --reuse-index scores the same index again.

Choose settings with --split train only. Its questions do not overlap with the
test questions, which are kept for the final score.
"""

import argparse
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from alembic.config import Config
from sqlalchemy import create_engine, func, make_url, select, text
from sqlalchemy.orm import Session

from alembic import command
from app.config import get_settings
from app.db import get_engine, get_sessionmaker
from app.embedding_space import validate_embedding_space
from app.embeddings import EmbeddingProvider, get_embedding_provider
from app.ingestion import ingest_document
from app.models import Chunk, Document
from app.reranking import get_cross_encoder_reranker
from app.search import hybrid_search, keyword_search, semantic_search
from benchmarks.dataset import (
    CORPUS_VERSION,
    DEFAULT_FOLDER,
    JUDGEMENTS_VERSION,
    SPLITS,
    SourceDocument,
    files_for,
    load_dataset,
    verified_path,
)
from benchmarks.scoring import Report, documents_from_chunks, score_run

MODES = ("keyword", "semantic", "hybrid", "hybrid + rerank")
PREFIX = "bench_"
CHUNK_LIMIT = 50
NDCG_AT = 10
RECALL_AT = 50


@contextmanager
def environment(**values: str) -> Iterator[None]:
    before = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    get_settings.cache_clear()
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value
        get_settings.cache_clear()


def benchmark_database_url(configured: str) -> str:
    url = make_url(configured)
    return url.set(database=f"{PREFIX}{url.database}").render_as_string(
        hide_password=False
    )


def recreate_database(url: str) -> None:
    target = make_url(url)
    server = create_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with server.connect() as connection:
        connection.execute(text(f'DROP DATABASE IF EXISTS "{target.database}"'))
        connection.execute(text(f'CREATE DATABASE "{target.database}"'))
    server.dispose()


def load_index(
    session: Session, provider: EmbeddingProvider, documents: Sequence[SourceDocument]
) -> None:
    for document in documents:
        ingest_document(
            session,
            provider,
            title=document.title,
            content=document.text,
            metadata={"source_id": document.id},
        )
    session.commit()


def require_loaded_index(
    session: Session, provider: EmbeddingProvider, documents: Sequence[SourceDocument]
) -> None:
    validate_embedding_space(session, provider.space)
    indexed = select(Document.doc_metadata["source_id"].astext).where(Document.chunks.any())
    if set(session.execute(indexed).scalars()) != {document.id for document in documents}:
        raise ValueError("the benchmark database does not hold this dataset; load it again")


def run_mode(
    session: Session, provider: EmbeddingProvider, mode: str, questions: Mapping[str, str]
) -> dict[str, list[str]]:
    source_ids = dict(
        session.execute(select(Document.id, Document.doc_metadata["source_id"].astext)).all()
    )

    def search(question: str) -> list[str]:
        if mode == "keyword":
            hits = keyword_search(session, question, CHUNK_LIMIT)
        elif mode == "semantic":
            hits = semantic_search(session, provider, question, CHUNK_LIMIT)
        else:
            hits = hybrid_search(session, provider, question, CHUNK_LIMIT)
        return documents_from_chunks(source_ids[hit.document_id] for hit in hits)

    rerank = "true" if mode == "hybrid + rerank" else "false"
    with environment(NOVA_RERANK_ENABLED=rerank):
        return {query: search(question) for query, question in questions.items()}


def model_version(model) -> str:
    """The Hugging Face revision fastembed loaded, taken from its cache folder."""
    return Path(model.model._model_dir).name[:8]


def render_report(reports: Mapping[str, Report], facts: Mapping[str, str]) -> str:
    lines = [
        "# SciFact results",
        "",
        "Written by `python -m benchmarks.scifact`.",
        "",
        f"| Mode | nDCG@{NDCG_AT} | Recall@{RECALL_AT} | Questions with no result |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {mode} | {report.ndcg:.3f} | {report.recall:.3f}"
        f" | {report.empty} of {report.queries} |"
        for mode, report in reports.items()
    ]
    return "\n".join([*lines, "", *(f"- {name}: {fact}" for name, fact in facts.items()), ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--output", type=Path, help="report file (default: one per split)")
    parser.add_argument(
        "--reuse-index",
        action="store_true",
        help="score the index an earlier run built instead of building a new one",
    )
    options = parser.parse_args()

    names = {"test": "scifact.md", "train": "scifact-train.md"}
    output = options.output or Path("benchmarks/results") / names[options.split]

    for file in files_for(options.split):
        verified_path(file, options.data)
    dataset = load_dataset(options.data, options.split)

    url = benchmark_database_url(get_settings().database_url)
    with environment(NOVA_DATABASE_URL=url, NOVA_EMBEDDING_PROVIDER="model"):
        settings = get_settings()
        provider = get_embedding_provider()
        if not options.reuse_index:
            recreate_database(url)
            command.upgrade(Config("alembic.ini"), "head")

        with get_sessionmaker()() as session:
            started = time.perf_counter()
            if options.reuse_index:
                require_loaded_index(session, provider, dataset.documents)
            else:
                load_index(session, provider, dataset.documents)
                session.execute(text("ANALYZE"))
            chunks = session.execute(select(func.count(Chunk.id))).scalar_one()
            print(f"{chunks} chunks ready in {time.perf_counter() - started:.0f}s", flush=True)

            reports = {}
            for mode in MODES:
                started = time.perf_counter()
                found = run_mode(session, provider, mode, dataset.questions)
                reports[mode] = score_run(
                    dataset.judgements, found, ndcg_at=NDCG_AT, recall_at=RECALL_AT
                )
                print(f"{mode}: {time.perf_counter() - started:.0f}s", flush=True)
        get_engine().dispose()

    facts = {
        "Dataset": f"BeIR/scifact@{CORPUS_VERSION[:8]},"
        f" BeIR/scifact-qrels@{JUDGEMENTS_VERSION[:8]} ({options.split})",
        "Size": f"{len(dataset.documents)} documents, {chunks} chunks,"
        f" {len(dataset.questions)} questions",
        "Embedding model": f"{settings.embedding_model}, files {model_version(provider._model)}",
        "Rerank model": f"{settings.rerank_model},"
        f" files {model_version(get_cross_encoder_reranker()._model)}",
        "Model runtime": f"fastembed {version('fastembed')}",
        "Chunking": f"{settings.chunk_max_words} words,"
        f" {settings.chunk_overlap_words} overlap",
        "Candidates per retriever": str(settings.search_candidate_pool),
        "Results per search": f"{CHUNK_LIMIT} chunks, combined into documents",
    }
    report = render_report(reports, facts)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
