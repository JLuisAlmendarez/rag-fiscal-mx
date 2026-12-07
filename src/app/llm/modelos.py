"""Catálogo de modelos: la única lista de qué modelos existen, de quién son y cómo se llaman.

Chainlit arma sus perfiles con él, la API valida el campo `modelo` contra él, Langfuse
y la tabla `consumo` guardan su `id`, y `crear_llm()` elige el proveedor a partir de él.
Agregar un modelo es agregarlo aquí y su precio en `precios.py` (un test revisa que estén
los dos).
"""

from dataclasses import dataclass
from typing import Literal

from app.llm.tipos import ConfiguracionLLMError

type Proveedor = Literal["anthropic", "openai"]


@dataclass(frozen=True)
class Modelo:
    id: str  # el de la API del proveedor: es el que se guarda en trazas y consumo
    proveedor: Proveedor
    nombre: str  # el que ve el usuario
    en_chat: bool = True  # ¿se ofrece en Chainlit y la API? Sonnet no: cuesta 20x más


MODELOS: tuple[Modelo, ...] = (
    Modelo("claude-haiku-5-5", "anthropic", "Claude Haiku 5.5"),
    Modelo("gpt-6-luna", "openai", "GPT-6 Luna"),
    Modelo("claude-sonnet-5-5", "anthropic", "Claude Sonnet 5.5", en_chat=False),
)


class ModeloDesconocidoError(ConfiguracionLLMError):
    """El modelo no está en el catálogo."""


def modelo_de(id_: str) -> Modelo:
    for m in MODELOS:
        if m.id == id_:
            return m
    conocidos = ", ".join(m.id for m in MODELOS)
    raise ModeloDesconocidoError(f"Modelo desconocido {id_!r} (conocidos: {conocidos}).")


def modelos_de_chat() -> tuple[Modelo, ...]:
    return tuple(m for m in MODELOS if m.en_chat)
