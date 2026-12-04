"""La migración 001 corre contra un Postgres + pgvector real (testcontainers)."""

import os
from collections.abc import Iterator

import psycopg
import pytest
from testcontainers.community.postgres import PostgresContainer  # pyright: ignore[reportMissingTypeStubs]

from app.config import get_settings
from app.migrate import main as migrar

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def database_url() -> Iterator[str]:
    # TEST_DATABASE_URL apunta a un Postgres vacío ya levantado; si no, se usa Docker.
    if url := os.environ.get("TEST_DATABASE_URL"):
        yield url
        return
    with PostgresContainer("pgvector/pgvector:pg17", driver=None) as pg:
        yield pg.get_connection_url()


@pytest.fixture(scope="module")
def conn(database_url: str) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    mp = pytest.MonkeyPatch()
    mp.setenv("DATABASE_URL", database_url)
    get_settings.cache_clear()
    migrar()
    migrar()  # idempotente: la segunda vez no aplica nada
    with psycopg.connect(database_url, autocommit=True) as c:
        yield c
    mp.undo()
    get_settings.cache_clear()


def test_tablas_y_catalogo(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    filas = conn.execute(
        "SELECT clave, nivel, reglamenta_a FROM ordenamientos ORDER BY clave"
    ).fetchall()
    assert len(filas) == 6
    assert ("RLISR", "reglamento", "LISR") in filas
    assert ("CFF", "ley", None) in filas


def test_chunk_con_vector_y_tsvector(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    vec = "[" + ",".join(["0.1"] * 1024) + "]"
    conn.execute(
        """INSERT INTO chunks (ordenamiento, nivel, articulo, encabezado, texto, embedding, hash)
           VALUES ('RLISR', 'reglamento', '37', 'RLISR › Artículo 37',
                   'Para los efectos del artículo 27 de la Ley, las deducciones...', %s, 'h1')""",
        (vec,),
    )
    fila = conn.execute(
        "SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('spanish', 'deducción')"
    ).fetchone()
    assert fila == (1,)


def test_nivel_debe_coincidir_con_ordenamiento(
    conn: psycopg.Connection[tuple[object, ...]],
) -> None:
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute(
            """INSERT INTO chunks (ordenamiento, nivel, articulo, encabezado, texto, hash)
               VALUES ('LISR', 'reglamento', '27', 'x', 'x', 'h2')"""
        )


def test_referencia(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    conn.execute(
        """INSERT INTO referencias (origen_ordenamiento, origen_articulo,
                                    destino_ordenamiento, destino_articulo, frase)
           VALUES ('RLISR', '37', 'LISR', '27', 'para los efectos del artículo 27 de la Ley')"""
    )
    fila = conn.execute(
        "SELECT origen_articulo FROM referencias "
        "WHERE destino_ordenamiento = 'LISR' AND destino_articulo = '27'"
    ).fetchone()
    assert fila == ("37",)
