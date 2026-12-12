"""Herramienta `buscar`: vector top-N → `rerank-3` → top-k, la búsqueda elegida en la Fase 2.

El SDK de Voyage y psycopg son síncronos: la búsqueda corre en un hilo aparte
(`asyncio.to_thread`) para no bloquear el grafo ni Chainlit mientras espera la red.
"""

import asyncio
import re
from collections.abc import Sequence
from typing import Protocol

import voyageai.error

from app.busqueda import Reordenador, Resultado, buscar_vector
from app.llm import Herramienta
from app.postgres import Consultas
from app.tools.base import HerramientaError

HERRAMIENTA = Herramienta(
    nombre="buscar",
    descripcion=(
        "Busca en el Código Fiscal de la Federación, la Ley del ISR, la Ley del IVA y sus "
        "reglamentos (CFF, LISR, LIVA, RCFF, RLISR, RLIVA). Regresa los textos más "
        "relevantes, cada uno con su ordenamiento y artículo. Usa una consulta corta con los "
        "términos de la ley; si la pregunta tiene varias partes, busca cada una por separado."
    ),
    esquema={
        "type": "object",
        "properties": {
            "consulta": {
                "type": "string",
                "description": "Qué buscar, en palabras parecidas a las de la ley.",
            }
        },
        "required": ["consulta"],
    },
)


class EmbedderConsulta(Protocol):
    def embeber_consulta(self, texto: str) -> list[float]: ...


class Buscador:
    """Ejecuta `buscar`. Recibe sus dependencias ya creadas para poder probarlo sin red."""

    def __init__(
        self,
        conn: Consultas,
        embedder: EmbedderConsulta,
        reranker: Reordenador,
        candidatos: int = 30,
        k: int = 5,
    ) -> None:
        self._conn = conn
        self._embedder = embedder
        self._reranker = reranker
        self._candidatos = candidatos
        self._k = k

    async def __call__(self, argumentos: dict[str, object]) -> str:
        consulta = str(argumentos.get("consulta", "")).strip()
        if not consulta:
            raise HerramientaError("Falta la consulta.")
        resultados = await asyncio.to_thread(self._buscar, consulta)
        return formatear(resultados)

    def _buscar(self, consulta: str) -> list[Resultado]:
        try:
            vector = self._embedder.embeber_consulta(consulta)
            candidatos = buscar_vector(self._conn, vector, self._candidatos)
            return self._reranker.reordenar(consulta, candidatos, self._k)
        except voyageai.error.AuthenticationError:
            raise  # llave inválida: fallaría siempre, que se detenga
        except voyageai.error.VoyageError as e:
            raise HerramientaError(f"La búsqueda falló: {e}") from e


# El encabezado que escribe `formatear`: "[LISR 93] (ley) ...". Exigir " (" después del
# corchete evita confundirlo con texto de la ley que empieza con "[…]".
_REFERENCIA = re.compile(r"^\[([^\]]+)\] \(", re.MULTILINE)


def referencias(salida: str) -> list[str]:
    """Los artículos que trajo una salida de `buscar`, sin repetir y en orden."""
    return list(dict.fromkeys(_REFERENCIA.findall(salida)))


def formatear(resultados: Sequence[Resultado]) -> str:
    """Los resultados como texto para el modelo: referencia, nivel y contenido de cada uno."""
    if not resultados:
        return "Sin resultados."
    bloques = [
        f"[{r.referencia}] ({r.nivel}) {r.encabezado}\n{r.texto.strip()}" for r in resultados
    ]
    return "\n\n---\n\n".join(bloques)
