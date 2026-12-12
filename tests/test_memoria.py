"""El pool compartido y la memoria de las conversaciones contra un Postgres real."""

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import cast

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.agente import Estado, Grafo, abrir_servicio, construir_grafo, estado_inicial
from app.agente.memoria import abrir_memoria, borrar_viejas
from app.config import Settings
from app.llm import Mensaje
from app.postgres import Base, Consultas
from tests.test_grafo import BUSCAR, BuscarFalso, LLMFalso, pide, texto

pytestmark = pytest.mark.integration

APP = "prueba-tope"  # application_name: distingue nuestras conexiones de las de otros tests


@pytest.fixture
def url(url_migrada: str) -> Iterator[str]:
    yield make_conninfo(url_migrada, application_name=APP)
    with psycopg.connect(url_migrada, autocommit=True) as c:
        c.execute("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes")


def _abiertas(conn: Consultas) -> int:
    fila = conn.execute(
        "SELECT count(*) FROM pg_stat_activity WHERE application_name = %(a)s", {"a": APP}
    ).fetchone()
    return int(str(fila[0])) if fila else 0


async def _preguntar(grafo: Grafo, pregunta: str, hilo: str = "ana:chat-1") -> Estado:
    final = await grafo.ainvoke(  # pyright: ignore[reportUnknownMemberType]
        estado_inicial(pregunta), {"configurable": {"thread_id": hilo}}, durability="exit"
    )
    return cast("Estado", final)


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


# --- Memoria -------------------------------------------------------------------------


def test_la_conversacion_sobrevive_a_un_reinicio(url: str) -> None:
    async def un_proceso(llm: LLMFalso, pregunta: str, hilo: str = "ana:chat-1") -> None:
        async with abrir_memoria(url, 2) as memoria:
            grafo = construir_grafo(llm, [(BUSCAR, BuscarFalso())], "s", None, memoria)
            await _preguntar(grafo, pregunta, hilo)

    asyncio.run(un_proceso(LLMFalso([pide("a"), texto("R1")]), "P1"))
    segundo, ajeno = LLMFalso([texto("R2")]), LLMFalso([texto("R3")])
    asyncio.run(un_proceso(segundo, "P2"))
    asyncio.run(un_proceso(ajeno, "P3", "beto:chat-1"))

    vistos, _ = segundo.llamadas[0]
    assert vistos == [
        Mensaje.usuario("P1"),
        texto("R1").mensaje,
        Mensaje.usuario("P2"),
    ]
    assert ajeno.llamadas[0][0] == [Mensaje.usuario("P3")]


def test_solo_se_borran_las_conversaciones_viejas(url: str) -> None:
    async def conversar() -> None:
        async with abrir_memoria(url, 1) as memoria:
            llm = LLMFalso([texto("R")] * 3)
            grafo = construir_grafo(llm, [(BUSCAR, BuscarFalso())], "s", None, memoria)
            await _preguntar(grafo, "P", "ana:vieja")
            await _preguntar(grafo, "P", "ana:nueva")
            await _preguntar(grafo, "P", "ana:retomada")

    asyncio.run(conversar())
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(
            "UPDATE checkpoints SET checkpoint = "
            "jsonb_set(checkpoint, '{ts}', to_jsonb((now() - interval '31 days')::text)) "
            "WHERE thread_id = 'ana:vieja'"
        )
        # Una conversación con un punto viejo y otro reciente sigue viva.
        conn.execute(
            "INSERT INTO checkpoints "
            "(thread_id, checkpoint_ns, checkpoint_id, checkpoint, metadata) "
            "SELECT thread_id, checkpoint_ns, '0', "
            "jsonb_set(checkpoint, '{ts}', to_jsonb((now() - interval '40 days')::text)), metadata "
            "FROM checkpoints WHERE thread_id = 'ana:retomada' LIMIT 1"
        )
        assert borrar_viejas(conn, 30) == 1
        assert borrar_viejas(conn, 30) == 0
        for tabla in ("checkpoints", "checkpoint_blobs"):
            filas = conn.execute(
                sql.SQL("SELECT DISTINCT thread_id FROM {} ORDER BY 1").format(
                    sql.Identifier(tabla)
                )
            ).fetchall()
            assert filas == [("ana:nueva",), ("ana:retomada",)]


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
        settings = _settings(url)
        with psycopg.connect(url, application_name="vigia", autocommit=True) as vigia:
            async with (
                abrir_servicio(settings) as servicio,
                abrir_memoria(url, 2) as memoria,
            ):
                assert "claude-haiku-5-5" in servicio.agentes
                assert "OPENAI_API_KEY" in servicio.no_disponibles["gpt-6-luna"]

                async def buscar(_: dict[str, object]) -> str:
                    await asyncio.to_thread(servicio.base.execute, "SELECT pg_sleep(0.05)")
                    return "[LISR 1] (ley) x"

                async def chat(n: int) -> None:
                    llm = LLMFalso([pide("a", "b"), texto(f"R{n}")])
                    grafo = construir_grafo(llm, [(BUSCAR, buscar)], "s", None, memoria)
                    final = await _preguntar(grafo, f"P{n}", f"u{n}:chat")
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
    async def probar() -> None:
        async with abrir_servicio(_settings("postgresql://x:x@127.0.0.1:1/x")) as servicio:
            assert "claude-haiku-5-5" in servicio.agentes

    asyncio.run(probar())
