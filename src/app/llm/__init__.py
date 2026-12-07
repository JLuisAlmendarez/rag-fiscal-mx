"""Capa LLM: el único lugar que habla con el modelo de lenguaje.

El grafo, Chainlit, el juez de DeepEval y las evals llaman a `crear_llm()` y usan la
interfaz `ClienteLLM` (`chat()` y `chat_stream()`); ninguno toca el SDK del proveedor.
"""

import anthropic

from app.config import Settings, get_settings
from app.llm.claude import ClaudeLLM
from app.llm.precios import costo_usd, es_prompt_largo
from app.llm.tipos import (
    BloqueOpaco,
    ClienteLLM,
    ConfiguracionLLMError,
    Evento,
    ExternoLLMError,
    Fin,
    FragmentoTexto,
    Herramienta,
    LlamadaHerramienta,
    LLMError,
    Mensaje,
    Respuesta,
    ResultadoHerramienta,
    Texto,
    Uso,
)

__all__ = [
    "BloqueOpaco",
    "ClaudeLLM",
    "ClienteLLM",
    "ConfiguracionLLMError",
    "Evento",
    "ExternoLLMError",
    "Fin",
    "FragmentoTexto",
    "Herramienta",
    "LLMError",
    "LlamadaHerramienta",
    "Mensaje",
    "Respuesta",
    "ResultadoHerramienta",
    "Texto",
    "Uso",
    "costo_usd",
    "crear_llm",
    "es_prompt_largo",
]


def crear_llm(settings: Settings | None = None) -> ClienteLLM:
    """El cliente del proveedor configurado, con el modelo de `ANTHROPIC_MODEL`."""
    settings = settings or get_settings()
    secreto = settings.anthropic_api_key
    llave = secreto.get_secret_value().strip() if secreto else ""
    if not llave:
        raise ConfiguracionLLMError("Falta ANTHROPIC_API_KEY en .env.")
    # max_retries: el SDK reintenta solo los errores pasajeros (429, 5xx, conexión).
    cliente = anthropic.AsyncAnthropic(api_key=llave, max_retries=3)
    return ClaudeLLM(cliente, settings.anthropic_model)
