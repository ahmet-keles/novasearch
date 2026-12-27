"""Fixtures for tests that need real PostgreSQL and Redis.

Point NOVA_DATABASE_URL / NOVA_REDIS_URL at running services (locally:
`docker compose up -d --wait`, then the defaults in .env.example match).
The tests never use those databases themselves: tests/conftest.py swaps in
dedicated ones on the same servers (see tests/isolation.py). The test
database is created and migrated once per session, cleared before every
test, and dropped at the end.
"""

from collections.abc import Iterator

import pytest
import redis
from alembic.config import Config
from fastapi.testclient import TestClient
from isolation import (
    clear_index,
    clear_redis,
    create_database,
    drop_database,
    require_test_database,
)

from alembic import command
from app.config import get_settings
from app.db import get_engine
from app.main import app
from app.metrics import metrics


@pytest.fixture(scope="session")
def migrated_database() -> Iterator[None]:
    url = get_settings().database_url
    create_database(url)
    try:
        with get_engine().connect() as connection:
            require_test_database(connection)
        command.upgrade(Config("alembic.ini"), "head")
        yield
    finally:
        get_engine().dispose()
        drop_database(url)


@pytest.fixture(scope="session")
def redis_client() -> Iterator[redis.Redis]:
    client = redis.Redis.from_url(get_settings().redis_url, decode_responses=True)
    clear_redis(client)
    yield client
    clear_redis(client)
    client.close()


@pytest.fixture
def client(migrated_database: None, redis_client: redis.Redis) -> TestClient:
    metrics.reset()
    with get_engine().begin() as connection:
        clear_index(connection)
    clear_redis(redis_client)

    return TestClient(app)
