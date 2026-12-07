"""buscar_articulo, reglamentacion_de y ley_de: identificadores y SQL contra Postgres real."""

import asyncio
from collections.abc import Coroutine, Iterator

import psycopg
import pytest

from app.busqueda import Conexion
from app.tools.base import HerramientaError
from app.tools.buscar import referencias
from app.tools.normas import LEYES, REGLAMENTOS, Normas, leer_argumentos, orden_natural

# --- Unitarios ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("crudo", "esperado"),
    [
        ("151", "151"),
        ("Artículo 27", "27"),
        ("69-b", "69-B"),
        ("1o", "1"),
        ("1o.-A bis", "1-A Bis"),
        ("18-h quáter", "18-H Quáter"),
    ],
)
def test_normaliza_el_articulo(crudo: str, esperado: str) -> None:
    validos = (*LEYES, *REGLAMENTOS)
    assert leer_argumentos({"ordenamiento": "lisr", "articulo": crudo}, validos) == (
        "LISR",
        esperado,
    )


def test_ordenamiento_invalido() -> None:
    with pytest.raises(HerramientaError, match="RLISR"):
        leer_argumentos({"ordenamiento": "RLISR", "articulo": "1"}, LEYES)  # no es una ley


def test_articulo_irreconocible() -> None:
    with pytest.raises(HerramientaError):
        leer_argumentos({"ordenamiento": "LISR", "articulo": "el de los viáticos"}, LEYES)


def test_orden_natural() -> None:
    assert sorted(["27-A", "9", "27", "152"], key=orden_natural) == ["9", "27", "27-A", "152"]


# --- Integración --------------------------------------------------------------------

_CHUNK = """
INSERT INTO chunks (ordenamiento, nivel, articulo, parte, total_partes, encabezado, texto,
                    hash, derogado)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""
_ARISTA = """
INSERT INTO referencias (origen_ordenamiento, origen_articulo, destino_ordenamiento,
                         destino_articulo, frase)
VALUES (%s, %s, %s, %s, %s)
"""
EXTERNA = "Código Civil Federal"


@pytest.fixture
def conn(url_migrada: str) -> Iterator[Conexion]:
    with psycopg.connect(url_migrada) as c:
        c.execute("DELETE FROM referencias")
        c.execute("DELETE FROM chunks")
        c.execute(
            "INSERT INTO ordenamientos (clave, nombre, nivel) VALUES (%s, %s, 'externa')"
            " ON CONFLICT DO NOTHING",
            (EXTERNA, EXTERNA),
        )
        chunks = [
            ("LISR", "ley", "93", 0, 2, "Primera parte de la LISR 93.", False),
            ("LISR", "ley", "93", 1, 2, "Segunda parte de la LISR 93.", False),
            ("RLISR", "reglamento", "152", 0, 1, "Viáticos sin comprobar.", False),
            ("RLISR", "reglamento", "155", 0, 1, "Casa habitación ante notario.", False),
            ("RLIVA", "reglamento", "2", 0, 1, "Artículo 2. Derogado.", True),
        ]
        for o, n, a, p, t, texto, d in chunks:
            c.execute(_CHUNK, (o, n, a, p, t, f"{o} › Artículo {a}", texto, f"h{o}{a}{p}", d))
        aristas = [
            ("RLISR", "152", "LISR", "93", "artículo 93, fracción XVII de la Ley"),
            ("RLISR", "155", "LISR", "93", "artículo 93, fracción XIX de la Ley"),
            ("RLISR", "155", EXTERNA, "2", "artículo 2 del Código Civil Federal"),
            ("RLISR", "155", "RLISR", "152", "artículo 152 de este Reglamento"),  # propia
        ]
        for fila in aristas:
            c.execute(_ARISTA, fila)
        yield c
        c.rollback()


def llamar(coro: Coroutine[object, object, str]) -> str:
    return asyncio.run(coro)


@pytest.mark.integration
def test_buscar_articulo_une_sus_partes(conn: Conexion) -> None:
    salida = llamar(Normas(conn).buscar_articulo({"ordenamiento": "LISR", "articulo": "93"}))
    assert salida == "[LISR 93] (ley)\nPrimera parte de la LISR 93.\nSegunda parte de la LISR 93."


@pytest.mark.integration
def test_buscar_articulo_derogado_y_ausente(conn: Conexion) -> None:
    normas = Normas(conn)
    derogado = llamar(normas.buscar_articulo({"ordenamiento": "RLIVA", "articulo": "2"}))
    assert derogado.startswith("[RLIVA 2] (reglamento) DEROGADO")
    ausente = llamar(normas.buscar_articulo({"ordenamiento": "CFF", "articulo": "999"}))
    assert ausente == "No existe el artículo 999 en CFF dentro del corpus."


@pytest.mark.integration
def test_reglamentacion_de_solo_trae_reglamento(conn: Conexion) -> None:
    salida = llamar(Normas(conn).reglamentacion_de({"ordenamiento": "LISR", "articulo": "93"}))
    assert salida.startswith("Artículos de reglamento que citan LISR 93: 2.")
    assert referencias(salida) == ["RLISR 152", "RLISR 155"]
    assert "Viáticos sin comprobar." in salida


@pytest.mark.integration
def test_ley_de_trae_ley_y_lista_las_externas(conn: Conexion) -> None:
    salida = llamar(Normas(conn).ley_de({"ordenamiento": "RLISR", "articulo": "155"}))
    assert referencias(salida) == ["LISR 93"]  # no la arista propia a RLISR 152
    assert f"- {EXTERNA}, artículo 2 (fuera del corpus)" in salida


@pytest.mark.integration
def test_sin_presupuesto_solo_lista(conn: Conexion) -> None:
    salida = llamar(
        Normas(conn, presupuesto_tokens=1).reglamentacion_de(
            {"ordenamiento": "LISR", "articulo": "93"}
        )
    )
    assert referencias(salida) == []
    assert "- RLISR 152: «artículo 93, fracción XVII de la Ley»" in salida
    assert "buscar_articulo" in salida


@pytest.mark.integration
def test_sin_aristas(conn: Conexion) -> None:
    normas = Normas(conn)
    assert llamar(normas.reglamentacion_de({"ordenamiento": "CFF", "articulo": "1"})) == (
        "Ningún artículo de reglamento cita CFF 1."
    )
    assert llamar(normas.ley_de({"ordenamiento": "RLIVA", "articulo": "2"})) == (
        "RLIVA 2 no cita ningún artículo de ley."
    )
