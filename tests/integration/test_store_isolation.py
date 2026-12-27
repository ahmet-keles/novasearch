"""The suite must never touch the stores the developer configured.

A child pytest run is pointed at a stand-in development database and Redis
database, each holding one entry, and both entries must survive it. The
stand-ins keep the real development data out of reach if this ever breaks.
"""

import os
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import redis
from fastapi.testclient import TestClient
from isolation import UnsafeTestStore, clear_index, clear_redis, require_test_database
from sqlalchemy import create_engine, make_url, text

from app.config import get_settings
from app.db import get_engine

pytestmark = pytest.mark.integration

ROOT = Path(__file__).parents[2]
STAND_IN_REDIS_DB = 14


def run_python(*args: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=ROOT,
        env=os.environ | env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.fixture
def development_database() -> Iterator[str]:
    url = make_url(get_settings().database_url).set(
        database=f"standin_{uuid.uuid4().hex[:12]}"
    )
    server = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with server.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{url.database}"'))
    try:
        rendered = url.render_as_string(hide_password=False)
        migrated = run_python(
            "alembic", "upgrade", "head", env={"NOVA_DATABASE_URL": rendered}
        )
        assert migrated.returncode == 0, migrated.stderr
        engine = create_engine(url)
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO documents (id, title, content)"
                    " VALUES (gen_random_uuid(), 'precious', 'keep me')"
                )
            )
        engine.dispose()
        yield rendered
    finally:
        with server.connect() as connection:
            connection.execute(text(f'DROP DATABASE "{url.database}" WITH (FORCE)'))
        server.dispose()


@pytest.fixture
def development_redis() -> Iterator[tuple[redis.Redis, str]]:
    options = redis.connection.parse_url(get_settings().redis_url)
    client = redis.Redis(**options | {"db": STAND_IN_REDIS_DB, "decode_responses": True})
    key = f"standin:{uuid.uuid4().hex}"
    client.set(key, "keep me", ex=300)
    yield client, key
    client.delete(key)
    client.close()


def stored_titles(database_url: str) -> list[str]:
    engine = create_engine(database_url)
    with engine.connect() as connection:
        found = list(connection.execute(text("SELECT title FROM documents")).scalars())
    engine.dispose()
    return found


def test_a_test_run_leaves_the_configured_stores_alone(
    development_database: str, development_redis: tuple[redis.Redis, str]
) -> None:
    client, key = development_redis
    host = client.connection_pool.connection_kwargs
    redis_url = f"redis://{host['host']}:{host['port']}/{STAND_IN_REDIS_DB}"

    result = run_python(
        "pytest",
        "-q",
        "tests/integration/test_search.py::test_hybrid_is_the_default_mode",
        env={"NOVA_DATABASE_URL": development_database, "NOVA_REDIS_URL": redis_url},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    assert stored_titles(development_database) == ["precious"]
    assert client.get(key) == "keep me"


@pytest.mark.parametrize("action", [clear_index, require_test_database])
def test_a_connection_to_the_development_database_is_refused(
    development_database: str, action
) -> None:
    engine = create_engine(development_database)
    with pytest.raises(UnsafeTestStore, match="standin_"):
        with engine.begin() as connection:
            action(connection)
    engine.dispose()

    assert stored_titles(development_database) == ["precious"]


def test_a_url_that_only_looks_like_the_test_database_is_refused(
    development_database: str,
) -> None:
    url = make_url(development_database)
    disguised = url.set(database="test_novasearch", query={"dbname": url.database})
    engine = create_engine(disguised)
    with pytest.raises(UnsafeTestStore, match="standin_"):
        with engine.begin() as connection:
            clear_index(connection)
    engine.dispose()

    assert stored_titles(development_database) == ["precious"]


def test_another_database_with_the_test_prefix_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    client.post("/documents", json={"title": "precious", "content": "keep me"})
    url = make_url(get_settings().database_url)
    expected = url.set(database="test_expected").render_as_string(hide_password=False)

    with get_engine().begin() as connection:
        with monkeypatch.context() as patched:
            patched.setenv("NOVA_DATABASE_URL", expected)
            get_settings.cache_clear()
            try:
                with pytest.raises(UnsafeTestStore, match="test_expected"):
                    clear_index(connection)
            finally:
                get_settings.cache_clear()

        titles = connection.execute(text("SELECT title FROM documents")).scalars()
        assert list(titles) == ["precious"]


def test_clearing_the_development_redis_is_refused(
    development_redis: tuple[redis.Redis, str],
) -> None:
    client, key = development_redis

    with pytest.raises(UnsafeTestStore):
        clear_redis(client)

    assert client.get(key) == "keep me"


def test_a_reserved_redis_database_holding_foreign_keys_is_refused(
    redis_client: redis.Redis,
) -> None:
    clear_redis(redis_client)
    redis_client.set("someone:else", "keep me", ex=60)
    try:
        with pytest.raises(UnsafeTestStore, match="someone:else"):
            clear_redis(redis_client)
        assert redis_client.get("someone:else") == "keep me"
    finally:
        redis_client.delete("someone:else")
