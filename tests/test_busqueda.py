"""La búsqueda vectorial contra un Postgres real con pgvector."""

from collections.abc import Iterator

import psycopg
import pytest

from app.busqueda import buscar_vector, vector_sql

pytestmark = pytest.mark.integration

type Conexion = psycopg.Connection[tuple[object, ...]]

_INSERTAR = """
INSERT INTO chunks (ordenamiento, nivel, articulo, parte, total_partes, encabezado, texto,
                    hash, derogado, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
"""


def _eje(i: int, peso: float = 1.0, eje0: float | None = None) -> list[float]:
    """Un vector de 1024 dimensiones con casi todo el peso en el eje i.

    `eje0` acerca el vector a la consulta (que vive en el eje 0) para fijar el orden.
    """
    v = [0.01] * 1024
    v[i] = peso
    if eje0 is not None:
        v[0] = eje0
    return v


@pytest.fixture
def conn(url_migrada: str) -> Iterator[Conexion]:
    """Una transacción que se deshace al final: la base compartida queda igual."""
    with psycopg.connect(url_migrada) as c:
        c.execute("DELETE FROM referencias")
        c.execute("DELETE FROM chunks")
        filas = [
            ("LISR", "ley", "151", 0, 2, "LISR › Artículo 151 (parte 1 de 2)", "a", _eje(0)),
            ("LISR", "ley", "151", 1, 2, "LISR › Artículo 151 (parte 2 de 2)", "b", _eje(0, 0.8)),
            ("RLISR", "reglamento", "264", 0, 1, "RLISR › Artículo 264", "c", _eje(1, eje0=0.5)),
            ("LIVA", "ley", "1", 0, 1, "LIVA › Artículo 1", "d", _eje(2)),
        ]
        for o, n, a, p, t, e, x, v in filas:
            c.execute(_INSERTAR, (o, n, a, p, t, e, x, f"h{o}{a}{p}", False, vector_sql(v)))
        # Un derogado con vector idéntico a la consulta y un chunk sin vector: ninguno sale.
        c.execute(
            _INSERTAR, ("CFF", "ley", "9", 0, 1, "CFF 9", "e", "h9", True, vector_sql(_eje(0)))
        )
        c.execute(
            "INSERT INTO chunks (ordenamiento, nivel, articulo, encabezado, texto, hash)"
            " VALUES ('CFF', 'ley', '10', 'CFF 10', 'f', 'h10')"
        )
        yield c
        c.rollback()


def test_ordena_por_similitud_y_respeta_k(conn: Conexion) -> None:
    resultados = buscar_vector(conn, _eje(0), k=3)
    assert [(r.referencia, r.parte) for r in resultados] == [
        ("LISR 151", 0),
        ("LISR 151", 1),
        ("RLISR 264", 0),
    ]
    assert resultados[0].similitud == pytest.approx(1.0)
    assert resultados[0].similitud >= resultados[1].similitud >= resultados[2].similitud


def test_excluye_derogados_y_chunks_sin_vector(conn: Conexion) -> None:
    referencias = {r.referencia for r in buscar_vector(conn, _eje(0), k=10)}
    assert referencias == {"LISR 151", "RLISR 264", "LIVA 1"}
