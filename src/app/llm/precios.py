"""Precios por modelo y el costo en dólares de una llamada.

La API regresa tokens, no dólares, y cada tipo de token tiene otro precio. Esta tabla
convierte el `Uso` de una llamada en USD: es lo que medirá el tope de gasto, lo que verá
Langfuse y lo que compara el agente contra `rag_rerank`.

Fuentes (hay que actualizarlas a mano si cambian):
- Anthropic: https://platform.claude.com/docs/en/build-with-claude/prompt-caching (2026-12-06)
- OpenAI: https://developers.openai.com/api/docs/models/gpt-6-luna (2026-12-07)
"""

from dataclasses import dataclass

from app.llm.tipos import ConfiguracionLLMError, Uso

MILLON = 1_000_000


@dataclass(frozen=True)
class Tarifa:
    """USD por millón de tokens."""

    entrada: float
    cache_escritura: float  # caché de 5 minutos, la única que usamos
    cache_lectura: float
    salida: float


@dataclass(frozen=True)
class Precio:
    normal: Tarifa
    # Haiku 5.5 y GPT-6 Luna cobran otra tarifa, a todos los tokens de la llamada, si el
    # prompt (entrada + caché escrita + caché leída) pasa de `umbral` tokens.
    largo: Tarifa | None = None
    umbral: int = 100_000


PRECIOS: dict[str, Precio] = {
    "claude-haiku-5-5": Precio(
        normal=Tarifa(entrada=0.10, cache_escritura=0.125, cache_lectura=0.01, salida=0.50),
        largo=Tarifa(entrada=0.50, cache_escritura=0.625, cache_lectura=0.05, salida=2.50),
    ),
    "claude-sonnet-5-5": Precio(
        normal=Tarifa(entrada=2.00, cache_escritura=2.50, cache_lectura=0.10, salida=10.00),
    ),
    # Mismo precio que Haiku hasta 272K de prompt; arriba, 2x la entrada y 1.5x la salida.
    "gpt-6-luna": Precio(
        normal=Tarifa(entrada=0.10, cache_escritura=0.125, cache_lectura=0.01, salida=0.50),
        largo=Tarifa(entrada=0.20, cache_escritura=0.25, cache_lectura=0.02, salida=0.75),
        umbral=272_000,
    ),
}


class ModeloSinPrecioError(ConfiguracionLLMError):
    """El modelo no está en la tabla: sin precio, el costo y el tope no serían confiables."""


def precio_de(modelo: str) -> Precio:
    try:
        return PRECIOS[modelo]
    except KeyError:
        conocidos = ", ".join(sorted(PRECIOS))
        raise ModeloSinPrecioError(
            f"No hay precio para {modelo!r} en app/llm/precios.py (conocidos: {conocidos})."
        ) from None


def es_prompt_largo(modelo: str, uso: Uso) -> bool:
    """¿Esta llamada cayó en la tarifa cara por tamaño de prompt?"""
    precio = precio_de(modelo)
    return precio.largo is not None and uso.prompt > precio.umbral


def costo_usd(modelo: str, uso: Uso) -> float:
    precio = precio_de(modelo)
    tarifa = precio.largo if precio.largo and uso.prompt > precio.umbral else precio.normal
    return (
        uso.entrada * tarifa.entrada
        + uso.cache_escritura * tarifa.cache_escritura
        + uso.cache_lectura * tarifa.cache_lectura
        + uso.salida * tarifa.salida
    ) / MILLON
