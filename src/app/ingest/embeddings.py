"""Textos a vectores con Voyage, en lotes que respetan los límites de la API."""

from collections.abc import Sequence
from typing import Protocol

import voyageai

from app.ingest.chunks import estimar_tokens

# Límites de voyage-4-large por petición: 1,000 textos y 120K tokens. Nuestra estimación
# de tokens (caracteres / 4.2) es aproximada, así que el lote se corta con holgura.
MAX_TEXTOS_POR_LOTE = 1000
MAX_TOKENS_POR_LOTE = 80_000


class Embedder(Protocol):
    """Lo único que la carga necesita: documentos in, vectores out (mismo orden)."""

    def embeber_documentos(self, textos: Sequence[str]) -> list[list[float]]: ...


def lotes(
    textos: Sequence[str],
    max_tokens: int = MAX_TOKENS_POR_LOTE,
    max_textos: int = MAX_TEXTOS_POR_LOTE,
) -> list[list[str]]:
    """Agrupa textos en orden sin pasar de `max_tokens` ni de `max_textos` por lote."""
    resultado: list[list[str]] = []
    actual: list[str] = []
    tokens = 0
    for texto in textos:
        t = estimar_tokens(texto)
        if actual and (tokens + t > max_tokens or len(actual) == max_textos):
            resultado.append(actual)
            actual, tokens = [], 0
        actual.append(texto)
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
        self.tokens_usados = 0

    def embeber_documentos(self, textos: Sequence[str]) -> list[list[float]]:
        vectores: list[list[float]] = []
        for lote in lotes(textos):
            r = self._cliente.embed(
                lote,
                model=self._modelo,
                input_type="document",  # en la consulta será "query": Voyage los distingue
                output_dimension=self._dimension,
            )
            vectores.extend([float(x) for x in v] for v in r.embeddings)
            self.tokens_usados += r.total_tokens
        return vectores
