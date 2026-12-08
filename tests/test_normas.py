"""Las herramientas de normas: identificadores y SQL contra Postgres real."""

import asyncio
from collections.abc import Coroutine, Iterator

import psycopg
import pytest

from app.busqueda import Conexion
from app.tools.base import HerramientaError
from app.tools.buscar import referencias
from app.tools.normas import LEYES, REGLAMENTOS, RMF, Normas, leer_argumentos, orden_natural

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
    reglas = ["2.10.1", "2.7.1.21", "2.7.1.9", "11.1.1"]
    assert sorted(reglas, key=orden_natural) == ["2.7.1.9", "2.7.1.21", "2.10.1", "11.1.1"]


@pytest.mark.parametrize("crudo", ["2.7.1.21", "2.7.1.21.", "Regla 2.7.1.21"])
def test_numero_de_regla(crudo: str) -> None:
    assert leer_argumentos({"ordenamiento": "rmf", "articulo": crudo}, (RMF,)) == (
        "RMF",
        "2.7.1.21",
    )


def test_regla_irreconocible() -> None:
    with pytest.raises(HerramientaError, match=r"2\.7\.1\.21"):
        leer_argumentos({"ordenamiento": "RMF", "articulo": "27"}, (RMF,))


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
            ("RMF", "rmf", "3.3.1.17", 0, 1, "Opción de no presentar el aviso.", False),
            ("RMF", "rmf", "3.17.11", 0, 1, "Ingresos por salarios exentos.", False),
        ]
        nombres = {"3.3.1.17": "Viáticos sin aviso", "3.17.11": "Declaración de asalariados"}
        for o, n, a, p, t, texto, d in chunks:
            etiqueta = f"Regla {a}. {nombres[a]}" if o == "RMF" else f"Artículo {a}"
            c.execute(_CHUNK, (o, n, a, p, t, f"{o} › {etiqueta}", texto, f"h{o}{a}{p}", d))
        aristas = [
            ("RLISR", "152", "LISR", "93", "artículo 93, fracción XVII de la Ley"),
            ("RLISR", "155", "LISR", "93", "artículo 93, fracción XIX de la Ley"),
            ("RLISR", "155", EXTERNA, "2", "artículo 2 del Código Civil Federal"),
            ("RLISR", "155", "RLISR", "152", "artículo 152 de este Reglamento"),  # propia
            ("RMF", "3.3.1.17", "LISR", "93", "LISR 93, RLISR 152"),
            ("RMF", "3.3.1.17", "RLISR", "152", "LISR 93, RLISR 152"),
            ("RMF", "3.17.11", "LISR", "93", "LISR 93, RMF 3.3.1.17."),
            ("RMF", "3.17.11", "RMF", "3.3.1.17", "LISR 93, RMF 3.3.1.17."),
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


# --- RMF ----------------------------------------------------------------------------


@pytest.mark.integration
def test_buscar_regla_trae_su_nombre(conn: Conexion) -> None:
    normas = Normas(conn)
    salida = llamar(normas.buscar_articulo({"ordenamiento": "RMF", "articulo": "3.17.11"}))
    assert salida == (
        "[RMF 3.17.11] (rmf) Regla 3.17.11. Declaración de asalariados\n"
        "Ingresos por salarios exentos."
    )
    ausente = llamar(normas.buscar_articulo({"ordenamiento": "RMF", "articulo": "9.9.9"}))
    assert ausente == "No existe la regla 9.9.9 en la RMF 2026."


@pytest.mark.integration
def test_reglas_de_un_articulo(conn: Conexion) -> None:
    salida = llamar(Normas(conn).reglas_de({"ordenamiento": "LISR", "articulo": "93"}))
    assert salida.startswith("Reglas de la RMF que citan LISR 93: 2.")
    assert referencias(salida) == ["RMF 3.3.1.17", "RMF 3.17.11"]  # en orden de regla


@pytest.mark.integration
def test_reglas_de_sin_presupuesto_lista_sus_nombres(conn: Conexion) -> None:
    normas = Normas(conn, presupuesto_tokens=1)
    salida = llamar(normas.reglas_de({"ordenamiento": "RLISR", "articulo": "152"}))
    assert "- RMF 3.3.1.17: «Regla 3.3.1.17. Viáticos sin aviso»" in salida


@pytest.mark.integration
def test_reglamentacion_de_no_mezcla_la_rmf(conn: Conexion) -> None:
    salida = llamar(Normas(conn).reglamentacion_de({"ordenamiento": "LISR", "articulo": "93"}))
    assert all(not r.startswith("RMF") for r in referencias(salida))


@pytest.mark.integration
def test_ley_de_una_regla_trae_todo_su_fundamento(conn: Conexion) -> None:
    normas = Normas(conn)
    salida = llamar(normas.ley_de({"ordenamiento": "RMF", "articulo": "3.17.11"}))
    assert salida.startswith("Fundamento que cita RMF 3.17.11: 2.")
    assert referencias(salida) == ["LISR 93", "RMF 3.3.1.17"]
    assert llamar(normas.reglas_de({"ordenamiento": "CFF", "articulo": "1"})) == (
        "Ninguna regla de la RMF cita CFF 1."
    )
