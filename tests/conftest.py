"""Point the whole suite at its own stores before any test uses the app."""

import os

from isolation import database_url_for_tests, redis_url_for_tests

from app.config import get_settings

_configured = get_settings()
os.environ["NOVA_DATABASE_URL"] = database_url_for_tests(_configured.database_url)
os.environ["NOVA_REDIS_URL"] = redis_url_for_tests(_configured.redis_url)
get_settings.cache_clear()
