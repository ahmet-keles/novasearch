"""The benchmark runner on a tiny dataset, without the real one or a download."""

import pytest
from fastapi.testclient import TestClient

import app.search
from app.config import get_settings
from app.db import get_sessionmaker
from app.embeddings import get_embedding_provider
from benchmarks.dataset import Dataset, SourceDocument
from benchmarks.scifact import (
    MODES,
    benchmark_database_url,
    load_index,
    render_report,
    require_loaded_index,
    run_mode,
)
from benchmarks.scoring import score_run

pytestmark = pytest.mark.integration

LONG_TEXT = " ".join(["Tomato soup needs ripe tomatoes and basil."] * 60)
DATASET = Dataset(
    documents=[
        SourceDocument("soup", "Recipe", LONG_TEXT),
        SourceDocument("cache", "Guide", "Redis keeps cached entries in memory."),
    ],
    questions={"q1": "tomato soup", "q2": "zeppelin"},
    judgements={"q1": {"soup": 1}, "q2": {"cache": 1}},
)


def run(mode: str) -> dict[str, list[str]]:
    provider = get_embedding_provider()
    with get_sessionmaker()() as session:
        load_index(session, provider, DATASET.documents)
        return run_mode(session, provider, mode, DATASET.questions)


def test_chunks_are_reported_as_one_document_and_misses_stay_empty(
    client: TestClient,
) -> None:
    found = run("keyword")

    assert found == {"q1": ["soup"], "q2": []}
    report = score_run(DATASET.judgements, found, ndcg_at=10, recall_at=50)
    assert (report.ndcg, report.queries, report.empty) == (0.5, 2, 1)


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_other_modes_rank_the_matching_document_first(
    client: TestClient, mode: str
) -> None:
    assert run(mode)["q1"] == ["soup", "cache"]


def test_only_the_rerank_mode_uses_the_reranker(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class PrefersCache:
        def rerank(self, query: str, documents: list[str]) -> list[float]:
            return [float("Redis" in document) for document in documents]

    monkeypatch.setattr(app.search, "get_cross_encoder_reranker", PrefersCache)

    assert run("hybrid + rerank")["q1"] == ["cache", "soup"]
    assert run("hybrid")["q1"] == ["soup", "cache"]
    assert get_settings().rerank_enabled is False


def test_an_existing_index_is_reused_only_when_it_matches(client: TestClient) -> None:
    provider = get_embedding_provider()
    with get_sessionmaker()() as session:
        load_index(session, provider, DATASET.documents)
        require_loaded_index(session, provider, DATASET.documents)

        with pytest.raises(ValueError, match="does not hold"):
            require_loaded_index(session, provider, DATASET.documents[:1])


def test_report_shows_every_mode_and_the_versions() -> None:
    perfect = score_run(
        DATASET.judgements, {"q1": ["soup"], "q2": []}, ndcg_at=10, recall_at=50
    )

    text = render_report({mode: perfect for mode in MODES}, {"Dataset": "tiny@1"})

    for mode in MODES:
        assert f"| {mode} | 0.500 | 0.500 | 1 of 2 |" in text
    assert "- Dataset: tiny@1" in text


def test_benchmark_has_its_own_database() -> None:
    url = benchmark_database_url("postgresql+psycopg://nova:nova@localhost:5442/novasearch")

    assert url == "postgresql+psycopg://nova:nova@localhost:5442/bench_novasearch"
