"""Capa LLM: el único lugar que habla con el modelo de lenguaje.

El grafo, Chainlit, el juez de DeepEval y las evals llaman a `crear_llm()` y usan la
interfaz `ClienteLLM` (`chat()` y `chat_stream()`); ninguno toca el SDK del proveedor.
"""

import anthropic
import openai
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.llm.claude import ClaudeLLM
from app.llm.gpt import GPTLLM
from app.llm.modelos import MODELOS, Modelo, ModeloDesconocidoError, modelo_de, modelos_de_chat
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
    "GPTLLM",
    "MODELOS",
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
    "Modelo",
    "ModeloDesconocidoError",
    "Respuesta",
    "ResultadoHerramienta",
    "Texto",
    "Uso",
    "costo_usd",
    "crear_llm",
    "es_prompt_largo",
    "modelo_de",
    "modelos_de_chat",
]


def crear_llm(settings: Settings | None = None, modelo: str | None = None) -> ClienteLLM:
    """El cliente para `modelo` (por omisión, `ANTHROPIC_MODEL`), del proveedor que le toca."""
    settings = settings or get_settings()
    m = modelo_de(modelo or settings.anthropic_model)
    # max_retries: los SDK reintentan solo los errores pasajeros (429, 5xx, conexión).
    if m.proveedor == "openai":
        llave = _llave(settings.openai_api_key, "OPENAI_API_KEY")
        cliente_openai = openai.AsyncOpenAI(api_key=llave, max_retries=3)
        return GPTLLM(cliente_openai, m.id, esfuerzo=settings.openai_reasoning_effort)
    llave = _llave(settings.anthropic_api_key, "ANTHROPIC_API_KEY")
    cliente = anthropic.AsyncAnthropic(api_key=llave, max_retries=3)
    return ClaudeLLM(cliente, m.id)


def _llave(secreto: SecretStr | None, variable: str) -> str:
    llave = secreto.get_secret_value().strip() if secreto else ""
    if not llave:
        raise ConfiguracionLLMError(f"Falta {variable} en .env.")
    return llave
