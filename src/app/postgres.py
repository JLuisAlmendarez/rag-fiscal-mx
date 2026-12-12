"""Acceso a Postgres compartido por todo el proceso (Chainlit o la API).

La instancia chica de Cloud SQL admite unas 25 conexiones, así que cada servicio tiene un tope
(`DB_CONEXIONES`) en lugar de abrir una por chat. `Base` presta una conexión por consulta, no
por pregunta: mientras el agente espera a Claude o a Voyage, no ocupa ninguna.
"""

from typing import Protocol

from psycopg import Cursor
from psycopg.abc import Params, QueryNoTemplate
from psycopg_pool import ConnectionPool

type Fila = tuple[object, ...]

# Segundos que una consulta espera una conexión libre (o a que la base responda).
ESPERA_S = 10.0


class Consultas(Protocol):
    """Lo que necesita quien consulta: una conexión suelta o `Base` sirven igual."""

    def execute(self, query: QueryNoTemplate, params: Params | None = None, /) -> Cursor[Fila]: ...


class Base:
    """Pool de conexiones en autocommit. Se usa con `with`: abre al entrar y cierra al salir.

    Abrirlo no exige que la base responda: las conexiones se crean con la primera consulta.
    """

    def __init__(self, url: str, maximo: int) -> None:
        self._pool = ConnectionPool(
            url,
            kwargs={"autocommit": True},
            min_size=0,
            max_size=maximo,
            timeout=ESPERA_S,
            # Si la base se reinició, descarta la conexión muerta en vez de prestarla.
            check=ConnectionPool.check_connection,
            open=False,
            name="consultas",
        )

    def __enter__(self) -> "Base":
        self._pool.open()
        return self

    def __exit__(self, *_: object) -> None:
        self._pool.close()

    def execute(self, query: QueryNoTemplate, params: Params | None = None, /) -> Cursor[Fila]:
        # El cursor ya trae todas las filas: se puede leer después de devolver la conexión.
        with self._pool.connection() as conn:
            return conn.execute(query, params)
