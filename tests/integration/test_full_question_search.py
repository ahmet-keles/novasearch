"""Full questions, titles and candidate depth.

Partial matching follows Elasticsearch's match query, which the BEIR BM25
baseline uses: words are combined with OR, and ranking decides the order.
Quoted phrases and -word keep the meaning websearch_to_tsquery gives them.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.db import get_sessionmaker
from app.embeddings import get_embedding_provider
from app.ingestion import ingest_document
from app.search import semantic_search

pytestmark = pytest.mark.integration

DOCUMENTS = {
    "Redis guide": "Redis is an in-memory data store. A cache keeps entries fresh.",
    "Soup recipe": "Simmer ripe tomatoes with basil and garlic.",
    "Memory notes": "Data about memory in the brain. Sleep helps memory.",
}


def add(client: TestClient, title: str, content: str) -> None:
    response = client.post("/documents", json={"title": title, "content": content})
    assert response.status_code == 201


def add_documents(client: TestClient) -> None:
    for title, content in DOCUMENTS.items():
        add(client, title, content)


def titles(client: TestClient, query: str, mode: str = "keyword") -> list[str]:
    response = client.get("/search", params={"q": query, "mode": mode})
    assert response.status_code == 200
    return [result["document_title"] for result in response.json()["results"]]


def test_a_full_question_finds_a_chunk_with_only_some_of_its_words(
    client: TestClient,
) -> None:
    add_documents(client)

    assert titles(client, "Which basil variety grows fastest in winter?") == ["Soup recipe"]


def test_a_hyphenated_word_in_a_question_is_not_required(client: TestClient) -> None:
    add_documents(client)

    assert titles(client, "Do low-temperature tomatoes need basil?") == ["Soup recipe"]


def test_matching_more_words_ranks_above_repeating_one_word(client: TestClient) -> None:
    add(client, "Repeats", "Basil. " * 12)
    add(client, "Covers", "Basil and garlic go with ripe tomatoes.")

    assert titles(client, "does basil or garlic suit ripe tomatoes best") == [
        "Covers",
        "Repeats",
    ]


def test_a_quoted_phrase_stays_required_while_other_words_are_optional(
    client: TestClient,
) -> None:
    add_documents(client)

    assert titles(client, '"data store" memory zeppelin') == ["Redis guide"]


def test_an_excluded_word_stays_excluded_while_other_words_are_optional(
    client: TestClient,
) -> None:
    add_documents(client)

    assert titles(client, "memory zeppelin -brain") == ["Redis guide"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ('"store data"', set()),
        ("memory -brain", {"Redis guide"}),
        ('"data store" -cache', set()),
        ('"data store" or "ripe tomatoes"', {"Redis guide", "Soup recipe"}),
        ('"store data', set()),
        ('"the" basil', {"Soup recipe"}),
        ("the of and", set()),
    ],
)
def test_existing_query_syntax_keeps_its_meaning(
    client: TestClient, query: str, expected: set[str]
) -> None:
    add_documents(client)

    assert set(titles(client, query)) == expected


@pytest.mark.parametrize("part", ["basil or ", '"basil" ', "-brain ", "basil's & | ! ( : * "])
def test_the_longest_allowed_query_is_answered(client: TestClient, part: str) -> None:
    add_documents(client)

    assert "Soup recipe" in titles(client, (part * 1000)[:1000])


def test_keyword_search_finds_a_word_that_is_only_in_the_title(client: TestClient) -> None:
    add_documents(client)

    assert titles(client, "recipe") == ["Soup recipe"]


def test_an_excluded_word_also_applies_to_the_title(client: TestClient) -> None:
    add_documents(client)

    assert titles(client, "basil -recipe") == []


def test_every_chunk_of_a_document_can_be_found_by_its_title(client: TestClient) -> None:
    add(client, "Zeppelin", " ".join(["Helium lifts the craft."] * 100))

    assert len(titles(client, "zeppelin")) > 1


@pytest.mark.parametrize("title", ["Zeppelin airships", "Tomato soup"])
def test_semantic_search_uses_the_title(client: TestClient, title: str) -> None:
    for each in ("Zeppelin airships", "Tomato soup"):
        add(client, each, "This page explains how it is made.")

    assert titles(client, title, mode="semantic")[0] == title


def test_results_show_the_chunk_text_without_the_title(client: TestClient) -> None:
    add_documents(client)

    response = client.get("/search", params={"q": "basil", "mode": "keyword"})

    assert response.json()["results"][0]["content"] == DOCUMENTS["Soup recipe"]


def test_semantic_search_through_the_index_returns_as_many_as_requested(
    client: TestClient,
) -> None:
    provider = get_embedding_provider()
    with get_sessionmaker()() as session:
        for number in range(60):
            ingest_document(
                session, provider, title=f"Note {number}", content=f"note {number}", metadata={}
            )
        session.commit()

        session.execute(text("SET LOCAL enable_seqscan = off"))
        session.execute(text("SET LOCAL enable_sort = off"))
        hits = semantic_search(session, provider, "note", 50)
        session.commit()

        assert len({hit.chunk_id for hit in hits}) == 50
        # The connection goes back to a pool, so the setting must not stay on it.
        assert session.execute(text("SHOW hnsw.ef_search")).scalar_one() == "40"


def test_a_pool_above_the_pgvector_maximum_still_searches(client: TestClient) -> None:
    add_documents(client)

    with get_sessionmaker()() as session:
        hits = semantic_search(session, get_embedding_provider(), "basil", 5000)

    assert len(hits) == len(DOCUMENTS)
