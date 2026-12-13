"""El pool compartido y el servicio completo contra un Postgres real."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from app.agente import abrir_servicio, construir_grafo, estado_inicial
from app.config import Settings
from app.postgres import Base, Consultas
from tests.test_grafo import BUSCAR, LLMFalso, pide, texto

pytestmark = pytest.mark.integration

APP = "prueba-tope"  # application_name: distingue nuestras conexiones de las de otros tests


@pytest.fixture
def url(url_migrada: str) -> str:
    return make_conninfo(url_migrada, application_name=APP)


def _abiertas(conn: Consultas) -> int:
    fila = conn.execute(
        "SELECT count(*) FROM pg_stat_activity WHERE application_name = %(a)s", {"a": APP}
    ).fetchone()
    return int(str(fila[0])) if fila else 0


# --- Pool ---------------------------------------------------------------------------


def test_muchas_consultas_a_la_vez_no_pasan_del_tope(url: str) -> None:
    with (
        psycopg.connect(url, application_name="vigia", autocommit=True) as vigia,
        Base(url, 3) as base,
        ThreadPoolExecutor(20) as hilos,
    ):

        def consulta(n: int) -> object:
            fila = base.execute("SELECT %(n)s::int, pg_sleep(0.05)", {"n": n}).fetchone()
            return fila[0] if fila else None

        pendientes = [hilos.submit(consulta, n) for n in range(20)]
        maximo = 0
        while not all(p.done() for p in pendientes):
            maximo = max(maximo, _abiertas(vigia))
        assert [p.result() for p in pendientes] == list(range(20))
    assert 1 <= maximo <= 3


def test_se_recupera_si_la_base_corta_las_conexiones(url: str) -> None:
    with (
        psycopg.connect(url, application_name="vigia", autocommit=True) as vigia,
        Base(url, 1) as base,
    ):
        base.execute("SELECT 1")
        vigia.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE application_name = %(a)s",
            {"a": APP},
        )
        assert base.execute("SELECT 1").fetchone() == (1,)


# --- Servicio completo ---------------------------------------------------------------


def _settings(url: str) -> Settings:
    # Llaves falsas: armar los agentes no llama a nadie.
    return Settings.model_validate(
        {
            "database_url": url,
            "anthropic_api_key": "falsa",
            "openai_api_key": "",
            "voyage_api_key": "falsa",
            "langfuse_public_key": None,
            "langfuse_secret_key": None,
            "db_conexiones": 5,
        }
    )


def test_diez_chats_a_la_vez_no_pasan_de_cinco_conexiones(url: str) -> None:
    async def probar() -> tuple[int, int]:
        with psycopg.connect(url, application_name="vigia", autocommit=True) as vigia:
            with abrir_servicio(_settings(url)) as servicio:
                assert "claude-haiku-5-5" in servicio.agentes
                assert "OPENAI_API_KEY" in servicio.no_disponibles["gpt-6-luna"]

                async def buscar(_: dict[str, object]) -> str:
                    await asyncio.to_thread(servicio.base.execute, "SELECT pg_sleep(0.05)")
                    return "[LISR 1] (ley) x"

                async def chat(n: int) -> None:
                    llm = LLMFalso([pide("a", "b"), texto(f"R{n}")])
                    grafo = construir_grafo(llm, [(BUSCAR, buscar)], "s", None, servicio.memoria)
                    final = await grafo.ainvoke(  # pyright: ignore[reportUnknownMemberType]
                        estado_inicial(f"P{n}"), {"configurable": {"thread_id": str(n)}}
                    )
                    assert final["llamadas"] == 2

                chats = asyncio.gather(*(chat(n) for n in range(10)))
                maximo = 0
                while not chats.done():
                    maximo = max(maximo, await asyncio.to_thread(_abiertas, vigia))
                await chats
            await asyncio.sleep(0.2)
            return maximo, _abiertas(vigia)

    maximo, al_cerrar = asyncio.run(probar())
    assert 1 <= maximo <= 5
    assert al_cerrar == 0  # nada queda abierto


def test_el_servicio_arranca_con_la_base_apagada() -> None:
    with abrir_servicio(_settings("postgresql://x:x@127.0.0.1:1/x")) as servicio:
        assert "claude-haiku-5-5" in servicio.agentes
