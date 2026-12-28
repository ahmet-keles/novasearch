"""Upgrading a database that already holds documents (revision 0004)."""

import uuid
from collections.abc import Iterator

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import text

from alembic import command
from app.db import get_engine

pytestmark = pytest.mark.integration

STORED = text(
    "SELECT d.id, d.title, d.content, c.id, c.content, c.embedding::text "
    "FROM documents d JOIN chunks c ON c.document_id = d.id"
)


@pytest.fixture
def config(client: TestClient) -> Iterator[Config]:
    config = Config("alembic.ini")
    command.downgrade(config, "0004")
    yield config
    command.upgrade(config, "head")


def add_old_document() -> None:
    vector = str([1.0] + [0.0] * 383)
    document = {"document": uuid.uuid4(), "chunk": uuid.uuid4(), "vector": vector}
    with get_engine().begin() as connection:
        connection.execute(
            text(
                "INSERT INTO documents (id, title, content) "
                "VALUES (:document, 'Zeppelin', 'It floats.')"
            ),
            document,
        )
        connection.execute(
            text(
                "INSERT INTO chunks (id, document_id, chunk_index, content, embedding) "
                "VALUES (:chunk, :document, 0, 'It floats.', :vector)"
            ),
            document,
        )


def stored_and_epoch() -> tuple[list, int]:
    with get_engine().connect() as connection:
        epoch = connection.execute(text("SELECT epoch FROM cache_epoch")).scalar_one()
        return connection.execute(STORED).all(), epoch


def test_upgrade_makes_old_titles_searchable_without_changing_stored_data(
    client: TestClient, config: Config
) -> None:
    add_old_document()
    before, old_epoch = stored_and_epoch()

    command.upgrade(config, "head")

    after, new_epoch = stored_and_epoch()
    assert after == before
    response = client.get("/search", params={"q": "zeppelin", "mode": "keyword"})
    assert [r["document_title"] for r in response.json()["results"]] == ["Zeppelin"]
    assert new_epoch > old_epoch


def test_downgrade_keeps_documents_and_chunks(client: TestClient, config: Config) -> None:
    add_old_document()
    before, _ = stored_and_epoch()

    command.upgrade(config, "head")
    command.downgrade(config, "0004")

    assert stored_and_epoch()[0] == before
