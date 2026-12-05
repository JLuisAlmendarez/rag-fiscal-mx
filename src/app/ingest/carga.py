"""Carga de chunks, vectores y aristas a Postgres, re-embebiendo solo lo que cambió.

Dos fases, a propósito separadas:

1. Sincronizar (una transacción): chunks y aristas quedan iguales a los PDFs. Un chunk
   nuevo o con texto distinto queda con `embedding` NULL: "pendiente de embeber".
2. Embeber (una transacción por lote): se piden a Voyage los pendientes y cada lote se
   guarda en cuanto llega. Si Voyage falla en el lote 7, los 6 anteriores ya están
   pagados y guardados; la siguiente corrida solo pide lo que falta.

La conexión debe estar en autocommit: así cada `conn.transaction()` es un COMMIT real
y no un savepoint dentro de una transacción que un error tiraría completa.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import psycopg

from app.ingest.chunks import Chunk, texto_para_embedding
from app.ingest.embeddings import Embedder, lotes, tokens_voyage
from app.ingest.tuberia import Documento

type Conexion = psycopg.Connection[tuple[object, ...]]
type Llave = tuple[str, str, int]  # (ordenamiento, artículo, parte): la UNIQUE de chunks
type Pendiente = tuple[int, str]  # (id del chunk, texto para embeber)

_UPSERT_CHUNK = """
INSERT INTO chunks (ordenamiento, nivel, titulo, capitulo, articulo, parte, total_partes,
                    encabezado, texto, ultima_reforma, hash, derogado)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (ordenamiento, articulo, parte) DO UPDATE SET
    nivel = EXCLUDED.nivel,
    titulo = EXCLUDED.titulo,
    capitulo = EXCLUDED.capitulo,
    total_partes = EXCLUDED.total_partes,
    encabezado = EXCLUDED.encabezado,
    texto = EXCLUDED.texto,
    ultima_reforma = EXCLUDED.ultima_reforma,
    derogado = EXCLUDED.derogado,
    -- El vector viejo solo sirve si el texto no cambió; si no, queda pendiente.
    embedding = CASE
        WHEN chunks.hash = EXCLUDED.hash AND NOT EXCLUDED.derogado THEN chunks.embedding
    END,
    hash = EXCLUDED.hash
"""

_INSERT_ARISTA = """
INSERT INTO referencias (origen_ordenamiento, origen_articulo,
                         destino_ordenamiento, destino_articulo, frase)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT DO NOTHING
"""


class TopeExcedidoError(Exception):
    """Embeber lo pendiente costaría más tokens que el tope de la corrida."""

    def __init__(self, estimados: int, tope: int) -> None:
        super().__init__(f"se estiman {estimados:,} tokens y el tope es {tope:,}")
        self.estimados = estimados
        self.tope = tope


@dataclass
class Resumen:
    chunks_nuevos: int = 0
    chunks_cambiados: int = 0
    chunks_iguales: int = 0
    chunks_borrados: int = 0
    tokens_estimados: int = 0  # de lo pendiente, antes de llamar a Voyage
    embebidos: int = 0
    sin_vector: int = 0  # pendientes que quedaron al terminar (sin embedder, o por el tope)
    aristas_internas: int = 0
    aristas_externas: int = 0
    aristas_descartadas: int = 0  # destino interno que no existe (error del parser)


def _sincronizar_chunks(
    conn: Conexion, documentos: Sequence[Documento], reembeber: bool, resumen: Resumen
) -> None:
    claves = [d.clave for d in documentos]
    existentes: dict[Llave, str] = {
        (str(o), str(a), int(str(p))): str(h)
        for o, a, p, h in conn.execute(
            "SELECT ordenamiento, articulo, parte, hash FROM chunks WHERE ordenamiento = ANY(%s)",
            (claves,),
        )
    }
    nuevos: dict[Llave, Chunk] = {
        (c.ordenamiento, c.articulo, c.parte): c for d in documentos for c in d.chunks
    }
    for llave, c in nuevos.items():
        previo = existentes.get(llave)
        if previo is None:
            resumen.chunks_nuevos += 1
        elif previo != c.hash:
            resumen.chunks_cambiados += 1
        else:
            resumen.chunks_iguales += 1

    # Lo que ya no existe (un artículo que antes tenía más partes) se borra.
    sobran = [k for k in existentes if k not in nuevos]
    resumen.chunks_borrados = len(sobran)
    with conn.cursor() as cur:
        cur.executemany(
            "DELETE FROM chunks WHERE ordenamiento = %s AND articulo = %s AND parte = %s", sobran
        )
        cur.executemany(
            _UPSERT_CHUNK,
            [
                (
                    c.ordenamiento,
                    c.nivel,
                    c.titulo,
                    c.capitulo,
                    c.articulo,
                    c.parte,
                    c.total_partes,
                    c.encabezado,
                    c.texto,
                    c.ultima_reforma,
                    c.hash,
                    c.derogado,
                )
                for c in nuevos.values()
            ],
        )
        # La fecha de la reforma más reciente del ordenamiento sale de sus artículos.
        cur.executemany(
            "UPDATE ordenamientos SET ultima_reforma = %s WHERE clave = %s",
            [
                (
                    max((a.ultima_reforma for a in d.articulos if a.ultima_reforma), default=None),
                    d.clave,
                )
                for d in documentos
            ],
        )
    if reembeber:
        # Todo queda pendiente; si la corrida se corta, la siguiente sigue donde quedó.
        conn.execute("UPDATE chunks SET embedding = NULL WHERE ordenamiento = ANY(%s)", (claves,))


def _cargar_aristas(conn: Conexion, documentos: Sequence[Documento], resumen: Resumen) -> None:
    claves = [d.clave for d in documentos]
    referencias = [r for d in documentos for r in d.referencias]
    # Las aristas se reconstruyen completas: es más simple que comparar una por una.
    conn.execute("DELETE FROM referencias WHERE origen_ordenamiento = ANY(%s)", (claves,))

    externas = sorted({r.destino_ordenamiento for r in referencias if r.externa})
    articulos = {
        (str(o), str(a))
        for o, a in conn.execute("SELECT DISTINCT ordenamiento, articulo FROM chunks")
    }
    validas = [
        r
        for r in referencias
        if r.externa or (r.destino_ordenamiento, r.destino_articulo) in articulos
    ]
    resumen.aristas_descartadas = len(referencias) - len(validas)
    resumen.aristas_externas = sum(r.externa for r in validas)
    resumen.aristas_internas = len(validas) - resumen.aristas_externas

    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO ordenamientos (clave, nombre, nivel) VALUES (%s, %s, 'externa') "
            "ON CONFLICT (clave) DO NOTHING",
            [(n, n) for n in externas],
        )
        cur.executemany(
            _INSERT_ARISTA,
            [
                (
                    r.origen_ordenamiento,
                    r.origen_articulo,
                    r.destino_ordenamiento,
                    r.destino_articulo,
                    r.frase,
                )
                for r in validas
            ],
        )
    # Una norma externa que ya nadie cita sobra.
    conn.execute(
        "DELETE FROM ordenamientos o WHERE nivel = 'externa' AND NOT EXISTS "
        "(SELECT 1 FROM referencias r WHERE r.destino_ordenamiento = o.clave)"
    )


def _pendientes(conn: Conexion) -> list[Pendiente]:
    """Los chunks sin vector. Los derogados nunca: no se buscan, se llega por id o arista."""
    return [
        (int(str(i)), texto_para_embedding(str(e), str(t)))
        for i, e, t in conn.execute(
            "SELECT id, encabezado, texto FROM chunks "
            "WHERE embedding IS NULL AND NOT derogado ORDER BY id"
        )
    ]


def _vector(v: list[float]) -> str:
    return "[" + ",".join(map(str, v)) + "]"


def _embeber_pendientes(
    conn: Conexion,
    embedder: Embedder,
    tope_tokens: int | None,
    resumen: Resumen,
) -> None:
    pendientes = _pendientes(conn)
    resumen.tokens_estimados = sum(tokens_voyage(t) for _, t in pendientes)
    if tope_tokens is not None and resumen.tokens_estimados > tope_tokens:
        raise TopeExcedidoError(resumen.tokens_estimados, tope_tokens)

    for lote in lotes(pendientes, texto=lambda p: p[1], max_tokens=embedder.max_tokens_por_lote):
        vectores = embedder.embeber_documentos([t for _, t in lote])
        with conn.transaction(), conn.cursor() as cur:  # cada lote se guarda solo
            cur.executemany(
                "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
                [(_vector(v), i) for (i, _), v in zip(lote, vectores, strict=True)],
            )
        resumen.embebidos += len(lote)


def cargar(
    conn: Conexion,
    documentos: Sequence[Documento],
    embedder: Embedder | None,
    *,
    reembeber: bool = False,
    tope_tokens: int | None = None,
) -> Resumen:
    """Deja la base igual a `documentos` y embebe lo pendiente (ver el docstring del módulo).

    - Sin `embedder` solo se sincroniza; lo nuevo queda pendiente para otra corrida.
    - `reembeber` marca todo como pendiente (por ejemplo, al cambiar de modelo).
    - `tope_tokens`: si lo pendiente se estima por encima, no se llama a Voyage y se
      lanza `TopeExcedidoError`. Los chunks y aristas ya quedaron cargados.
    """
    if not conn.autocommit:
        raise ValueError("cargar() necesita una conexión en autocommit")
    resumen = Resumen()
    with conn.transaction():
        _sincronizar_chunks(conn, documentos, reembeber, resumen)
        _cargar_aristas(conn, documentos, resumen)
    try:
        if embedder is not None:
            _embeber_pendientes(conn, embedder, tope_tokens, resumen)
    finally:
        resumen.sin_vector = len(_pendientes(conn))
    return resumen
