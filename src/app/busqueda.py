"""Búsqueda sobre los chunks: vectorial y, encima, un reranker que reordena candidatos."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import psycopg
import voyageai

from app.ingest.chunks import texto_para_embedding
from app.postgres import Consultas

type Conexion = psycopg.Connection[tuple[object, ...]]

# `<=>` es la distancia coseno de pgvector (0 = misma dirección); el índice HNSW de
# chunks usa vector_cosine_ops, así que este ORDER BY lo aprovecha. Los derogados no
# tienen vector, pero el filtro explícito deja clara la regla.
_VECTORIAL = """
SELECT id, ordenamiento, nivel, articulo, parte, encabezado, texto,
       1 - (embedding <=> %(v)s::vector) AS similitud
FROM chunks
WHERE embedding IS NOT NULL AND NOT derogado
ORDER BY embedding <=> %(v)s::vector
LIMIT %(k)s
"""


@dataclass(frozen=True)
class Resultado:
    id: int
    ordenamiento: str
    nivel: str
    articulo: str
    parte: int
    encabezado: str
    texto: str
    similitud: float  # coseno: 1 es idéntico
    puntaje_rerank: float | None = None  # relevancia según el reranker, si pasó por él

    @property
    def referencia(self) -> str:
        """'LISR 151': la misma forma que usa el golden set."""
        return f"{self.ordenamiento} {self.articulo}"


def vector_sql(v: Sequence[float]) -> str:
    """El literal de texto que pgvector convierte con ::vector."""
    return "[" + ",".join(map(str, v)) + "]"


def buscar_vector(conn: Consultas, vector: Sequence[float], k: int = 5) -> list[Resultado]:
    """Los k chunks vigentes más parecidos al vector de la consulta, del más al menos."""
    filas = conn.execute(_VECTORIAL, {"v": vector_sql(vector), "k": k}).fetchall()
    return [
        Resultado(
            id=int(str(i)),
            ordenamiento=str(o),
            nivel=str(n),
            articulo=str(a),
            parte=int(str(p)),
            encabezado=str(e),
            texto=str(t),
            similitud=float(str(s)),
        )
        for i, o, n, a, p, e, t, s in filas
    ]


def articulos_en_orden(resultados: Sequence[Resultado]) -> list[str]:
    """Las referencias de los resultados sin repetir, en el orden en que aparecen.

    Un artículo largo puede ocupar varios lugares con distintas partes; para las
    métricas cuenta una vez, en la posición de su primera parte.
    """
    vistos: dict[str, None] = {}
    for r in resultados:
        vistos.setdefault(r.referencia, None)
    return list(vistos)


# --- Reranker -----------------------------------------------------------------------
#
# La búsqueda vectorial compara vectores calculados por separado: es rápida pero burda.
# El reranker lee la pregunta junto con cada chunk y juzga qué tan bien lo contesta: es
# más preciso y más caro, así que solo reordena unos cuantos candidatos del vector.


class Reordenador(Protocol):
    def reordenar(self, pregunta: str, resultados: Sequence[Resultado], k: int) -> list[Resultado]:
        """Los k resultados más relevantes para la pregunta, del más al menos."""
        ...


class _PuntajeRerank(Protocol):
    @property
    def index(self) -> int: ...
    @property
    def relevance_score(self) -> float: ...


class _RespuestaRerank(Protocol):
    @property
    def results(self) -> Sequence[_PuntajeRerank]: ...
    @property
    def total_tokens(self) -> int: ...


class _ClienteRerank(Protocol):
    def rerank(
        self, query: str, documents: list[str], model: str, top_k: int | None = None
    ) -> _RespuestaRerank: ...


class VoyageReranker:
    def __init__(self, api_key: str, modelo: str, cliente: _ClienteRerank | None = None) -> None:
        # `cliente` se inyecta en los tests; en uso normal es el de Voyage (o Atlas).
        self._cliente: _ClienteRerank = cliente or voyageai.Client(  # pyright: ignore[reportPrivateImportUsage]
            api_key=api_key, max_retries=3
        )
        self.modelo = modelo
        self.tokens_usados = 0  # Voyage cobra por los tokens de pregunta + documentos

    def reordenar(self, pregunta: str, resultados: Sequence[Resultado], k: int) -> list[Resultado]:
        if not resultados:
            return []
        # Con el encabezado, el reranker sabe de qué ordenamiento y artículo es el texto.
        documentos = [texto_para_embedding(r.encabezado, r.texto) for r in resultados]
        respuesta = self._cliente.rerank(pregunta, documentos, model=self.modelo, top_k=k)
        self.tokens_usados += respuesta.total_tokens
        return [
            replace(resultados[p.index], puntaje_rerank=float(p.relevance_score))
            for p in respuesta.results
        ]
