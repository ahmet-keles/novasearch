import pytest
import redis
from isolation import (
    REDIS_DB,
    UnsafeTestStore,
    create_database,
    database_url_for_tests,
    drop_database,
    redis_url_for_tests,
)

SERVER = "postgresql+psycopg://nova:s%40crt@localhost:1"


def redis_db(url: str) -> int:
    return redis.Redis.from_url(url).connection_pool.connection_kwargs["db"]


def test_database_name_is_prefixed_and_the_rest_of_the_url_is_kept() -> None:
    assert (
        database_url_for_tests(f"{SERVER}/novasearch?connect_timeout=3")
        == f"{SERVER}/test_novasearch?connect_timeout=3"
    )


@pytest.mark.parametrize("name", ["", "n" * 59])
def test_database_name_that_cannot_be_prefixed_is_refused(name: str) -> None:
    with pytest.raises(UnsafeTestStore):
        database_url_for_tests(f"{SERVER}/{name}")


@pytest.mark.parametrize(
    "configured",
    [
        "redis://localhost:6389/0",
        "redis://localhost:6389",
        "redis://:secret@localhost:6389/3?socket_timeout=2",
        "redis://localhost:6389?db=4",
        "unix:///tmp/redis.sock?db=2",
    ],
)
def test_redis_url_moves_to_the_reserved_database(configured: str) -> None:
    assert redis_db(redis_url_for_tests(configured)) == REDIS_DB


def test_redis_database_reserved_for_tests_cannot_be_the_configured_one() -> None:
    with pytest.raises(UnsafeTestStore):
        redis_url_for_tests(f"redis://localhost:6389/{REDIS_DB}")


@pytest.mark.parametrize("action", [create_database, drop_database])
def test_only_databases_with_the_test_prefix_are_created_or_dropped(action) -> None:
    with pytest.raises(UnsafeTestStore):
        action(f"{SERVER}/novasearch")
