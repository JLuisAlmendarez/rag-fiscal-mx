"""La herramienta `buscar`: formato, errores y una búsqueda contra Postgres real."""

import asyncio
from collections.abc import Iterator, Sequence

import psycopg
import pytest
import voyageai.error

from app.busqueda import Conexion, Resultado, vector_sql
from app.tools import buscar as modulo
from app.tools.base import HerramientaError
from app.tools.buscar import Buscador, formatear, referencias


def resultado(ordenamiento: str, articulo: str, nivel: str = "ley") -> Resultado:
    return Resultado(
        id=1,
        ordenamiento=ordenamiento,
        nivel=nivel,
        articulo=articulo,
        parte=0,
        encabezado=f"{ordenamiento} › Artículo {articulo}",
        texto=f"  Texto de {ordenamiento} {articulo}.  ",
        similitud=0.9,
    )


class EmbedderFalso:
    def __init__(self, vector: list[float] | None = None, error: Exception | None = None) -> None:
        self._vector = vector or [0.0]
        self._error = error

    def embeber_consulta(self, texto: str) -> list[float]:
        if self._error:
            raise self._error
        return self._vector


class RerankerFalso:
    """Deja el orden del vector y corta en k; guarda cuántos candidatos recibió."""

    def __init__(self) -> None:
        self.recibidos = 0

    def reordenar(self, pregunta: str, resultados: Sequence[Resultado], k: int) -> list[Resultado]:
        self.recibidos = len(resultados)
        return list(resultados[:k])


def llamar(buscador: Buscador, consulta: str) -> str:
    return asyncio.run(buscador({"consulta": consulta}))


# --- Unitarios (sin red ni base) ----------------------------------------------------


def test_formatear() -> None:
    salida = formatear([resultado("LISR", "93"), resultado("RLISR", "155", "reglamento")])

    assert salida.startswith("[LISR 93] (ley) LISR › Artículo 93\nTexto de LISR 93.")
    assert "[RLISR 155] (reglamento)" in salida
    assert formatear([]) == "Sin resultados."


def test_referencias_ignora_corchetes_del_texto() -> None:
    salida = formatear([resultado("CFF", "22"), resultado("CFF", "22-A"), resultado("CFF", "22")])
    salida += "\n[…] texto de la ley que empieza con corchetes"
    assert referencias(salida) == ["CFF 22", "CFF 22-A"]


def test_usa_candidatos_y_k(monkeypatch: pytest.MonkeyPatch) -> None:
    pedidos: list[int] = []

    def vector_falso(conn: Conexion, vector: Sequence[float], k: int = 5) -> list[Resultado]:
        pedidos.append(k)
        return [resultado("LIVA", str(i)) for i in range(k)]

    monkeypatch.setattr(modulo, "buscar_vector", vector_falso)
    reranker = RerankerFalso()
    buscador = Buscador(None, EmbedderFalso(), reranker, candidatos=30, k=5)  # pyright: ignore[reportArgumentType]

    salida = llamar(buscador, "tasa")
    assert pedidos == [30]
    assert reranker.recibidos == 30
    assert salida.count("[LIVA ") == 5


def test_consulta_vacia() -> None:
    buscador = Buscador(None, EmbedderFalso(), RerankerFalso())  # pyright: ignore[reportArgumentType]
    with pytest.raises(HerramientaError):
        llamar(buscador, "   ")


def test_falla_de_voyage_es_recuperable() -> None:
    embedder = EmbedderFalso(error=voyageai.error.ServiceUnavailableError("caído"))
    buscador = Buscador(None, embedder, RerankerFalso())  # pyright: ignore[reportArgumentType]
    with pytest.raises(HerramientaError, match="caído"):
        llamar(buscador, "tasa")


def test_llave_invalida_detiene() -> None:
    embedder = EmbedderFalso(error=voyageai.error.AuthenticationError("llave"))
    buscador = Buscador(None, embedder, RerankerFalso())  # pyright: ignore[reportArgumentType]
    with pytest.raises(voyageai.error.AuthenticationError):
        llamar(buscador, "tasa")


# --- Integración: Postgres real -----------------------------------------------------

_INSERTAR = """
INSERT INTO chunks (ordenamiento, nivel, articulo, parte, total_partes, encabezado, texto,
                    hash, derogado, embedding)
VALUES (%s, %s, %s, 0, 1, %s, %s, %s, false, %s::vector)
"""


def _eje(i: int) -> list[float]:
    v = [0.01] * 1024
    v[i] = 1.0
    return v


@pytest.fixture
def conn(url_migrada: str) -> Iterator[Conexion]:
    with psycopg.connect(url_migrada) as c:
        c.execute("DELETE FROM referencias")
        c.execute("DELETE FROM chunks")
        for o, n, a, eje in [("LIVA", "ley", "1", 0), ("RLIVA", "reglamento", "45", 1)]:
            c.execute(
                _INSERTAR,
                (o, n, a, f"{o} › Artículo {a}", f"Texto {a}", f"h{o}{a}", vector_sql(_eje(eje))),
            )
        yield c
        c.rollback()


@pytest.mark.integration
def test_busca_en_postgres(conn: Conexion) -> None:
    buscador = Buscador(conn, EmbedderFalso(_eje(0)), RerankerFalso(), candidatos=2, k=1)
    salida = llamar(buscador, "tasa del IVA")

    assert salida == "[LIVA 1] (ley) LIVA › Artículo 1\nTexto 1"
