"""Rate limiting por usuario contra Postgres, con la hora fija para no depender del reloj."""

from collections.abc import Iterator
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import psycopg
import pytest

from app.busqueda import Conexion
from app.limites import Cuota, Gasto, registrar, revisar

pytestmark = pytest.mark.integration

MX = ZoneInfo("America/Mexico_City")
AHORA = datetime(2026, 12, 7, 15, 30, tzinfo=MX)
CUOTA = Cuota(preguntas_hora=3, usd_dia=0.01)


@pytest.fixture
def conn(url_migrada: str) -> Iterator[Conexion]:
    with psycopg.connect(url_migrada) as c:
        yield c
        c.rollback()


def _preguntas(conn: Conexion, usuario: str, *minutos_atras: int, costo: float = 0.001) -> None:
    for m in minutos_atras:
        registrar(conn, usuario, Gasto("claude-haiku-5-5", costo, 1), AHORA - timedelta(minutes=m))


def test_sin_consumo_puede_preguntar(conn: Conexion) -> None:
    assert revisar(conn, "ana", "usuario", CUOTA, AHORA) is None


def test_limite_por_hora_con_ventana_movil(conn: Conexion) -> None:
    _preguntas(conn, "ana", 50, 20, 5)  # 3 en la última hora
    aviso = revisar(conn, "ana", "usuario", CUOTA, AHORA)
    assert aviso is not None
    assert "3 preguntas por hora" in aviso
    # La más vieja de la ventana fue a las 14:40: vuelve a poder a las 15:40.
    assert "15:40" in aviso
    # 61 minutos después de esa, ya salió de la ventana.
    assert revisar(conn, "ana", "usuario", CUOTA, AHORA + timedelta(minutes=11)) is None


def test_las_de_hace_mas_de_una_hora_no_cuentan(conn: Conexion) -> None:
    _preguntas(conn, "ana", 90, 75, 61)
    assert revisar(conn, "ana", "usuario", CUOTA, AHORA) is None


def test_limite_de_gasto_por_dia(conn: Conexion) -> None:
    _preguntas(conn, "beto", 300, 200, costo=0.005)  # 0.01 USD hoy, fuera de la hora
    aviso = revisar(conn, "beto", "usuario", CUOTA, AHORA)
    assert aviso is not None
    assert "mañana" in aviso


def test_el_gasto_de_ayer_no_cuenta(conn: Conexion) -> None:
    # 15:30 de hoy - 16 h = 23:30 de ayer en Ciudad de México.
    _preguntas(conn, "beto", 16 * 60, costo=1.0)
    assert revisar(conn, "beto", "usuario", CUOTA, AHORA) is None


def test_admin_no_tiene_limites(conn: Conexion) -> None:
    _preguntas(conn, "jluis", 1, 2, 3, 4, costo=1.0)
    assert revisar(conn, "jluis", "admin", CUOTA, AHORA) is None


def test_cada_usuario_lleva_su_cuenta(conn: Conexion) -> None:
    _preguntas(conn, "ana", 1, 2, 3)
    assert revisar(conn, "ana", "usuario", CUOTA, AHORA) is not None
    assert revisar(conn, "carla", "usuario", CUOTA, AHORA) is None


def test_el_consumo_guarda_el_modelo_y_los_limites_suman_todos(conn: Conexion) -> None:
    registrar(conn, "ana", Gasto("gpt-6-luna", 0.006, 2), AHORA - timedelta(minutes=5))
    registrar(conn, "ana", Gasto("claude-haiku-5-5", 0.006, 1), AHORA - timedelta(minutes=4))
    filas = conn.execute(
        "SELECT modelo, llamadas FROM consumo WHERE usuario = 'ana' ORDER BY creado_en"
    ).fetchall()
    assert filas == [("gpt-6-luna", 2), ("claude-haiku-5-5", 1)]
    # 0.012 USD entre los dos modelos pasa el tope de 0.01: el límite es del usuario
    assert revisar(conn, "ana", "usuario", CUOTA, AHORA) is not None
