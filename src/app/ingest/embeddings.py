"""Textos a vectores con Voyage, en lotes que respetan los límites de la API."""

import math
from collections.abc import Callable, Sequence
from typing import Protocol

import voyageai

# Medido en la primera ingesta: 2,560,373 caracteres = 688,110 tokens de Voyage (3.72).
# Se redondea hacia abajo para que la estimación sobre (y no sub) estime el gasto.
# Es distinto de chunks.CARACTERES_POR_TOKEN (4.2): ese decide dónde partir los
# artículos y cambiarlo movería todos los hashes.
CARACTERES_POR_TOKEN_VOYAGE = 3.5

# Límites de voyage-4-large por petición: 1,000 textos y 120K tokens.
MAX_TEXTOS_POR_LOTE = 1000
MAX_TOKENS_POR_LOTE = 100_000


def tokens_voyage(texto: str) -> int:
    """Estimación (holgada) de lo que Voyage va a cobrar por `texto`."""
    return math.ceil(len(texto) / CARACTERES_POR_TOKEN_VOYAGE)


class Embedder(Protocol):
    """Un lote de documentos in, sus vectores out (mismo orden).

    Quien llama parte los lotes; el embedder dice hasta cuántos tokens acepta cada uno,
    porque el límite depende del modelo (voyage-4-large: 120K; voyage-4-lite: 1M).
    """

    @property
    def max_tokens_por_lote(self) -> int: ...

    def embeber_documentos(self, textos: Sequence[str]) -> list[list[float]]: ...


def lotes[T](
    elementos: Sequence[T],
    texto: Callable[[T], str],
    max_tokens: int = MAX_TOKENS_POR_LOTE,
    max_textos: int = MAX_TEXTOS_POR_LOTE,
) -> list[list[T]]:
    """Agrupa en orden sin pasar de `max_tokens` ni de `max_textos` por lote."""
    resultado: list[list[T]] = []
    actual: list[T] = []
    tokens = 0
    for elemento in elementos:
        t = tokens_voyage(texto(elemento))
        if actual and (tokens + t > max_tokens or len(actual) == max_textos):
            resultado.append(actual)
            actual, tokens = [], 0
        actual.append(elemento)
        tokens += t
    if actual:
        resultado.append(actual)
    return resultado


class VoyageEmbedder:
    def __init__(self, api_key: str, modelo: str, dimension: int) -> None:
        # El cliente detecta solo si la llave es de Atlas (ai.mongodb.com) o de Voyage.
        self._cliente = voyageai.Client(api_key=api_key, max_retries=3)  # pyright: ignore[reportPrivateImportUsage]
        self._modelo = modelo
        self._dimension = dimension
        self.tokens_usados = 0  # lo que reportó Voyage: el número real, no la estimación

    @property
    def max_tokens_por_lote(self) -> int:
        return MAX_TOKENS_POR_LOTE

    def embeber_documentos(self, textos: Sequence[str]) -> list[list[float]]:
        r = self._cliente.embed(
            list(textos),
            model=self._modelo,
            input_type="document",  # en la consulta será "query": Voyage los distingue
            output_dimension=self._dimension,
        )
        self.tokens_usados += r.total_tokens
        return [[float(x) for x in v] for v in r.embeddings]

    def embeber_consulta(self, texto: str) -> list[float]:
        """El vector de una pregunta. Mismo modelo y dimensión que los documentos."""
        r = self._cliente.embed(
            [texto],
            model=self._modelo,
            input_type="query",  # Voyage antepone una instrucción de búsqueda distinta
            output_dimension=self._dimension,
        )
        self.tokens_usados += r.total_tokens
        return [float(x) for x in r.embeddings[0]]
