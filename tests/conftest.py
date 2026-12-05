"""Fixtures compartidas: un solo Postgres + pgvector para toda la corrida de tests."""

import os
from collections.abc import Iterator

import pytest
from testcontainers.community.postgres import PostgresContainer  # pyright: ignore[reportMissingTypeStubs]

from app.config import get_settings
from app.migrate import main as migrar


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    # TEST_DATABASE_URL apunta a un Postgres vacío ya levantado; si no, se usa Docker.
    if url := os.environ.get("TEST_DATABASE_URL"):
        yield url
        return
    with PostgresContainer("pgvector/pgvector:pg17", driver=None) as pg:
        yield pg.get_connection_url()


@pytest.fixture(scope="session")
def url_migrada(database_url: str) -> str:
    """El mismo Postgres, con todas las migraciones aplicadas."""
    mp = pytest.MonkeyPatch()
    mp.setenv("DATABASE_URL", database_url)
    get_settings.cache_clear()
    try:
        migrar()
        migrar()  # idempotente: la segunda vez no aplica nada (y no debe fallar)
    finally:
        mp.undo()
        get_settings.cache_clear()
    return database_url
