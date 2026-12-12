"""Arma el agente completo con la configuración: LLM, búsqueda, prompt y límites.

La usan la terminal (`python -m app.agente`), Chainlit y la API, para que corran el mismo
agente. Chainlit y la API usan `abrir_servicio`: un solo juego de agentes, conexiones y memoria
por proceso, para todos los usuarios.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass

import psycopg
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.agente.grafo import Grafo, Limites, construir_grafo
from app.agente.memoria import abrir_memoria, borrar_viejas
from app.agente.prompt import SISTEMA
from app.busqueda import Conexion, VoyageReranker
from app.config import Settings
from app.ingest.embeddings import VoyageEmbedder
from app.llm import (
    ClienteLLM,
    ConfiguracionLLMError,
    Mensaje,
    ResultadoHerramienta,
    crear_llm,
    modelos_de_chat,
)
from app.observabilidad import LLMObservado, crear_observador, observar_herramienta
from app.postgres import Base, Consultas
from app.tools.buscar import HERRAMIENTA as BUSCAR
from app.tools.buscar import Buscador, referencias
from app.tools.normas import Normas

logger = logging.getLogger(__name__)

CONEXIONES_MEMORIA = 2  # de las `db_conexiones`; las demás son para consultas
UN_DIA_S = 24 * 60 * 60


class ConfiguracionAgenteError(Exception):
    """Falta una llave o un dato de configuración para armar el agente."""


def conectar(settings: Settings) -> Conexion:
    """Una conexión suelta, para la terminal y las evals."""
    # autocommit: el agente solo lee, y así no deja una transacción abierta en Postgres.
    return psycopg.connect(settings.database_url, autocommit=True)


def crear_agente(
    settings: Settings,
    conn: Consultas,
    llm: ClienteLLM | None = None,
    sistema: str = SISTEMA,
    *,
    memoria: BaseCheckpointSaver[str] | None = None,
) -> Grafo:
    """El agente listo para usar. `sistema` cambia solo en las evals (pide un bloque JSON).

    `llm`: por omisión, el de `ANTHROPIC_MODEL`; para otro modelo del catálogo,
    `crear_llm(settings, "gpt-6-luna")`.
    Con `memoria` recuerda los turnos anteriores de cada `thread_id`; varios agentes (uno por
    modelo) pueden compartirla.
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
    return construir_grafo(cliente, herramientas, sistema, limites, memoria)


@dataclass(frozen=True)
class Servicio:
    """Lo que comparten todas las preguntas de un proceso."""

    base: Consultas
    agentes: Mapping[str, Grafo]  # id del modelo → su agente (solo los que tienen llave)
    no_disponibles: Mapping[str, str]  # id del modelo → por qué no está (p. ej., falta su llave)


@asynccontextmanager
async def abrir_servicio(settings: Settings) -> AsyncGenerator[Servicio]:
    """Abre conexiones y memoria, y arma un agente por modelo del catálogo de chat.

    Los agentes comparten la memoria: una conversación puede cambiar de modelo. Arranca aunque
    la base no responda; en ese caso fallan las consultas, no el proceso.
    """
    consultas = max(settings.db_conexiones - CONEXIONES_MEMORIA, 1)
    memoria_max = settings.db_conexiones - consultas
    with Base(settings.database_url, consultas) as base:
        async with abrir_memoria(settings.database_url, memoria_max) as memoria:
            agentes: dict[str, Grafo] = {}
            no_disponibles: dict[str, str] = {}
            for m in modelos_de_chat():
                try:
                    llm = crear_llm(settings, m.id)
                    agentes[m.id] = crear_agente(settings, base, llm, memoria=memoria)
                except (ConfiguracionLLMError, ConfiguracionAgenteError) as e:
                    no_disponibles[m.id] = str(e)
            limpieza = asyncio.create_task(_limpiar_cada_dia(base, settings.conversaciones_dias))
            try:
                yield Servicio(base, agentes, no_disponibles)
            finally:
                limpieza.cancel()
                with suppress(asyncio.CancelledError):
                    await limpieza


async def _limpiar_cada_dia(base: Consultas, dias: int) -> None:
    """Borra las conversaciones viejas al arrancar y luego una vez al día."""
    while True:
        try:
            if n := await asyncio.to_thread(borrar_viejas, base, dias):
                logger.info("Conversaciones borradas por antigüedad: %d", n)
        except psycopg.Error as e:  # base apagada o sin migrar: se reintenta mañana
            logger.warning("No se pudieron borrar las conversaciones viejas: %s", e)
        await asyncio.sleep(UN_DIA_S)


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
