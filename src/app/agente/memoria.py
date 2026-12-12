"""Memoria de las conversaciones en Postgres, con el checkpointer de LangGraph.

Sobrevive a reinicios y la comparten las instancias de un servicio: en Cloud Run se apagan y
se multiplican. Sus tablas (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`) las define
LangGraph y las crea `python -m app.migrate`, no las migraciones de yoyo.

Guarda las preguntas sin enmascarar, así que una conversación se borra a los
`CONVERSACIONES_DIAS` de su última pregunta.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import LiteralString

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from app.agente.grafo import crear_serde
from app.postgres import ESPERA_S, Consultas


async def _viva(conn: AsyncConnection[DictRow]) -> None:
    """Falla si la conexión murió (la base se reinició): el pool la cambia por otra."""
    await conn.execute("")


@asynccontextmanager
async def abrir_memoria(url: str, maximo: int) -> AsyncGenerator[AsyncPostgresSaver]:
    """El checkpointer sobre su propio pool: LangGraph necesita conexiones asíncronas."""
    async with AsyncConnectionPool(
        url,
        connection_class=AsyncConnection[DictRow],
        # Lo que exige el checkpointer de LangGraph.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        min_size=0,
        max_size=maximo,
        timeout=ESPERA_S,
        check=_viva,
        open=False,
        name="memoria",
    ) as pool:
        yield AsyncPostgresSaver(pool, serde=crear_serde())


def crear_tablas(url: str) -> None:
    """Crea o actualiza las tablas de LangGraph. Se puede repetir sin efecto."""
    with PostgresSaver.from_conn_string(url) as memoria:
        memoria.setup()


# En una sola instrucción: o se borra la conversación de las tres tablas, o de ninguna.
_BORRAR: LiteralString = """
WITH viejas AS (
    SELECT thread_id FROM checkpoints GROUP BY thread_id
    HAVING max((checkpoint->>'ts')::timestamptz) < now() - make_interval(days => %(dias)s)
), blobs AS (
    DELETE FROM checkpoint_blobs WHERE thread_id IN (SELECT thread_id FROM viejas)
), escrituras AS (
    DELETE FROM checkpoint_writes WHERE thread_id IN (SELECT thread_id FROM viejas)
), borradas AS (
    DELETE FROM checkpoints WHERE thread_id IN (SELECT thread_id FROM viejas)
    RETURNING thread_id
)
SELECT count(DISTINCT thread_id) FROM borradas
"""


def borrar_viejas(conn: Consultas, dias: int) -> int:
    """Borra las conversaciones sin preguntas en los últimos `dias`; regresa cuántas."""
    fila = conn.execute(_BORRAR, {"dias": dias}).fetchone()
    return int(str(fila[0])) if fila else 0
