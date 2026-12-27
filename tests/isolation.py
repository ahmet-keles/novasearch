"""Dedicated PostgreSQL and Redis databases for the test suite.

The naming and lifecycle follow Django's test runner: the test database is
the configured name prefixed with ``test_``, created on the same server
before the tests and destroyed after them.
https://docs.djangoproject.com/en/stable/topics/testing/overview/#the-test-database

Redis has numbered databases instead of names, so the suite reserves one.
Everything that deletes data goes through this module, which asks the live
connection where it points instead of trusting configuration.
"""

from urllib.parse import parse_qsl, urlencode

import redis
from sqlalchemy import Connection, create_engine, make_url, text

from app.config import get_settings

PREFIX = "test_"
REDIS_DB = 15
REDIS_KEY_PREFIX = "novasearch:"
MAX_NAME_BYTES = 63


class UnsafeTestStore(RuntimeError):
    """The tests were about to change a store that is not theirs."""


def database_url_for_tests(configured: str) -> str:
    url = make_url(configured)
    name = f"{PREFIX}{url.database or ''}"
    if name == PREFIX or len(name.encode()) > MAX_NAME_BYTES:
        raise UnsafeTestStore(
            f"cannot derive a test database name from {url.database!r}: it must be"
            f" set and leave room for {PREFIX!r} within {MAX_NAME_BYTES} bytes"
        )
    return url.set(database=name).render_as_string(hide_password=False)


def redis_url_for_tests(configured: str) -> str:
    if redis.connection.parse_url(configured).get("db") == REDIS_DB:
        raise UnsafeTestStore(
            f"NOVA_REDIS_URL uses database {REDIS_DB}, which the tests reserve and"
            " clear; configure another database number"
        )
    base, _, query = configured.partition("?")
    return f"{base}?{urlencode(dict(parse_qsl(query)) | {'db': REDIS_DB})}"


def create_database(url: str) -> None:
    drop_database(url)
    _on_server(url, 'CREATE DATABASE "{}"')


def drop_database(url: str) -> None:
    _on_server(url, 'DROP DATABASE IF EXISTS "{}"')


def _on_server(url: str, statement: str) -> None:
    target = make_url(url)
    _require_test_name(target.database)
    engine = create_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with engine.connect() as connection:
            connection.execute(text(statement.format(target.database)))
    finally:
        engine.dispose()


def _require_test_name(name: str | None) -> None:
    if not (name or "").startswith(PREFIX):
        raise UnsafeTestStore(
            f"refusing to touch database {name!r}: tests only use databases named"
            f" {PREFIX}*"
        )


def require_test_database(connection: Connection) -> None:
    """Check the live connection, because a URL can name one database and reach another."""
    actual = connection.execute(text("SELECT current_database()")).scalar_one()
    _require_test_name(actual)
    expected = make_url(get_settings().database_url).database
    if actual != expected:
        raise UnsafeTestStore(
            f"refusing to touch database {actual!r}: this run owns {expected!r}"
        )


def clear_index(connection: Connection) -> None:
    """Delete all documents and unclaim the embedding space."""
    require_test_database(connection)
    connection.execute(text("TRUNCATE documents CASCADE"))
    connection.execute(
        text(
            "UPDATE embedding_space"
            " SET provider = NULL, model_name = NULL, dimension = NULL"
        )
    )


def clear_redis(client: redis.Redis) -> None:
    """Empty the reserved Redis database, unless someone else is using it."""
    number = client.connection_pool.connection_kwargs.get("db", 0)
    if number != REDIS_DB:
        raise UnsafeTestStore(
            f"refusing to clear Redis database {number}: tests only use {REDIS_DB}"
        )
    for key in client.scan_iter():
        if not key.startswith(REDIS_KEY_PREFIX):
            raise UnsafeTestStore(
                f"refusing to clear Redis database {REDIS_DB}: it holds {key!r},"
                " which NovaSearch did not write"
            )
    client.flushdb()
