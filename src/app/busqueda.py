"""Búsqueda sobre los chunks. Por ahora solo la vectorial; la híbrida (RRF) viene después."""

from collections.abc import Sequence
from dataclasses import dataclass

import psycopg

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

    @property
    def referencia(self) -> str:
        """'LISR 151': la misma forma que usa el golden set."""
        return f"{self.ordenamiento} {self.articulo}"


def vector_sql(v: Sequence[float]) -> str:
    """El literal de texto que pgvector convierte con ::vector."""
    return "[" + ",".join(map(str, v)) + "]"


def buscar_vector(conn: Conexion, vector: Sequence[float], k: int = 5) -> list[Resultado]:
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
