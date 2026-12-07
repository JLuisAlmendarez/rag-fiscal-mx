"""Arma el agente completo con la configuración: LLM, búsqueda, prompt y límites.

La usan la terminal (`python -m app.agente`) y Chainlit, para que los dos corran el mismo
agente.
"""

from collections.abc import Sequence

import psycopg
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.agente.grafo import Grafo, Limites, construir_grafo, crear_memoria
from app.agente.prompt import SISTEMA
from app.busqueda import Conexion, VoyageReranker
from app.config import Settings
from app.ingest.embeddings import VoyageEmbedder
from app.llm import ClienteLLM, Mensaje, ResultadoHerramienta, crear_llm
from app.observabilidad import LLMObservado, crear_observador, observar_herramienta
from app.tools.buscar import HERRAMIENTA as BUSCAR
from app.tools.buscar import Buscador, referencias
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
    *,
    memoria: bool | BaseCheckpointSaver[str] = False,
) -> Grafo:
    """El agente listo para usar. `sistema` cambia solo en las evals (pide un bloque JSON).

    `llm`: por omisión, el de `ANTHROPIC_MODEL`; para otro modelo del catálogo,
    `crear_llm(settings, "gpt-6-luna")`.
    `memoria=True` (Chainlit): recuerda los turnos anteriores de cada `thread_id`. Un
    checkpointer en vez de True lo comparten varios agentes (la API: uno por modelo).
    """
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
    limites = Limites(settings.max_tool_calls, settings.tope_pregunta_usd, settings.memoria_turnos)
    # Orden fijo: las definiciones forman parte del prefijo de la caché de prompt.
    herramientas = [(BUSCAR, buscador), *Normas(conn).herramientas()]
    cliente: ClienteLLM = llm or crear_llm(settings)
    # Con llaves de Langfuse, cada llamada al modelo y a una herramienta queda en la traza
    # de la pregunta (la abre quien llama al grafo). Sin llaves, no se envuelve nada.
    observador = crear_observador(settings)
    if observador.activo:
        cliente = LLMObservado(cliente, observador)
        herramientas = [(h, observar_herramienta(h.nombre, f, observador)) for h, f in herramientas]
    checkpointer = (
        memoria if not isinstance(memoria, bool) else crear_memoria() if memoria else None
    )
    return construir_grafo(cliente, herramientas, sistema, limites, checkpointer)


def articulos_leidos(mensajes: Sequence[Mensaje]) -> list[str]:
    """Los artículos que le devolvieron las herramientas al agente, sin repetir y en orden.

    Sobre el estado final de una pregunta son los de esa pregunta: `preparar` quita del
    historial los resultados de herramientas de turnos anteriores.
    """
    refs: list[str] = []
    for m in mensajes:
        for b in m.bloques:
            if isinstance(b, ResultadoHerramienta) and not b.es_error:
                refs += referencias(b.contenido)
    return list(dict.fromkeys(refs))
