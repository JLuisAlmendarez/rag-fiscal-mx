"""Arma el agente completo con la configuración: LLM, búsqueda, prompt y límites.

La usan la terminal (`python -m app.agente`) y Chainlit, para que los dos corran el mismo
agente.
"""

import psycopg

from app.agente.grafo import Grafo, Limites, construir_grafo
from app.agente.prompt import SISTEMA
from app.busqueda import Conexion, VoyageReranker
from app.config import Settings
from app.ingest.embeddings import VoyageEmbedder
from app.llm import ClienteLLM, crear_llm
from app.tools.buscar import HERRAMIENTA as BUSCAR
from app.tools.buscar import Buscador
from app.tools.normas import Normas


class ConfiguracionAgenteError(Exception):
    """Falta una llave o un dato de configuración para armar el agente."""


def conectar(settings: Settings) -> Conexion:
    # autocommit: el agente solo lee, y así una sesión larga de Chainlit no deja una
    # transacción abierta en Postgres.
    return psycopg.connect(settings.database_url, autocommit=True)


def crear_agente(
    settings: Settings,
    conn: Conexion,
    llm: ClienteLLM | None = None,
    sistema: str = SISTEMA,
) -> Grafo:
    """El agente listo para usar. `sistema` cambia solo en las evals (pide un bloque JSON)."""
    secreto = settings.voyage_api_key
    llave_voyage = secreto.get_secret_value().strip() if secreto else ""
    if not llave_voyage:
        raise ConfiguracionAgenteError("Falta VOYAGE_API_KEY en .env.")
    buscador = Buscador(
        conn,
        VoyageEmbedder(llave_voyage, settings.voyage_model, settings.embedding_dim),
        VoyageReranker(llave_voyage, settings.voyage_rerank_model),
        candidatos=settings.rerank_candidates,
        k=settings.rerank_top_k,
    )
    limites = Limites(settings.max_tool_calls, settings.tope_pregunta_usd)
    # Orden fijo: las definiciones forman parte del prefijo de la caché de prompt.
    herramientas = [(BUSCAR, buscador), *Normas(conn).herramientas()]
    return construir_grafo(llm or crear_llm(settings), herramientas, sistema, limites)
