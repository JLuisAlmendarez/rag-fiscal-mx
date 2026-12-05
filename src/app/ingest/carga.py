"""Carga de chunks, vectores y aristas a Postgres, re-embebiendo solo lo que cambió."""

from collections.abc import Sequence
from dataclasses import dataclass

import psycopg

from app.ingest.chunks import Chunk
from app.ingest.embeddings import Embedder
from app.ingest.tuberia import Documento

type Conexion = psycopg.Connection[tuple[object, ...]]
type Llave = tuple[str, str, int]  # (ordenamiento, artículo, parte): la UNIQUE de chunks

_UPSERT_CHUNK = """
INSERT INTO chunks (ordenamiento, nivel, titulo, capitulo, articulo, parte, total_partes,
                    encabezado, texto, embedding, ultima_reforma, hash, derogado)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s)
ON CONFLICT (ordenamiento, articulo, parte) DO UPDATE SET
    nivel = EXCLUDED.nivel,
    titulo = EXCLUDED.titulo,
    capitulo = EXCLUDED.capitulo,
    total_partes = EXCLUDED.total_partes,
    encabezado = EXCLUDED.encabezado,
    texto = EXCLUDED.texto,
    ultima_reforma = EXCLUDED.ultima_reforma,
    derogado = EXCLUDED.derogado,
    -- Sin vector nuevo, se conserva el viejo solo si el texto no cambió.
    embedding = CASE
        WHEN EXCLUDED.embedding IS NULL AND chunks.hash = EXCLUDED.hash
             AND NOT EXCLUDED.derogado THEN chunks.embedding
        ELSE EXCLUDED.embedding
    END,
    hash = EXCLUDED.hash
"""

_INSERT_ARISTA = """
INSERT INTO referencias (origen_ordenamiento, origen_articulo,
                         destino_ordenamiento, destino_articulo, frase)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT DO NOTHING
"""


@dataclass
class Resumen:
    chunks_nuevos: int = 0
    chunks_cambiados: int = 0
    chunks_iguales: int = 0
    chunks_borrados: int = 0
    embebidos: int = 0
    aristas_internas: int = 0
    aristas_externas: int = 0
    aristas_descartadas: int = 0  # destino interno que no existe (error del parser)


def _vector(v: list[float] | None) -> str | None:
    return None if v is None else "[" + ",".join(map(str, v)) + "]"


def _cargar_chunks(
    conn: Conexion,
    documentos: Sequence[Documento],
    embedder: Embedder | None,
    reembeber: bool,
    resumen: Resumen,
) -> None:
    claves = [d.clave for d in documentos]
    existentes: dict[Llave, tuple[str, bool]] = {
        (str(o), str(a), int(str(p))): (str(h), bool(v))
        for o, a, p, h, v in conn.execute(
            "SELECT ordenamiento, articulo, parte, hash, embedding IS NOT NULL "
            "FROM chunks WHERE ordenamiento = ANY(%s)",
            (claves,),
        )
    }
    nuevos: dict[Llave, Chunk] = {
        (c.ordenamiento, c.articulo, c.parte): c for d in documentos for c in d.chunks
    }

    # 1. Qué hay que embeber: lo nuevo, lo que cambió y lo que quedó sin vector.
    #    Los derogados nunca: no se buscan, solo se llega a ellos por id o por arista.
    por_embeber: list[Llave] = []
    for llave, c in nuevos.items():
        previo = existentes.get(llave)
        if previo is None:
            resumen.chunks_nuevos += 1
        elif previo[0] != c.hash:
            resumen.chunks_cambiados += 1
        else:
            resumen.chunks_iguales += 1
        if not c.derogado and (reembeber or previo is None or previo[0] != c.hash or not previo[1]):
            por_embeber.append(llave)

    vectores: dict[Llave, list[float]] = {}
    if embedder is not None and por_embeber:
        textos = [nuevos[k].para_embedding for k in por_embeber]
        vectores = dict(zip(por_embeber, embedder.embeber_documentos(textos), strict=True))
        resumen.embebidos = len(vectores)

    # 2. Lo que ya no existe (un artículo que antes tenía más partes) se borra.
    sobran = [k for k in existentes if k not in nuevos]
    with conn.cursor() as cur:
        cur.executemany(
            "DELETE FROM chunks WHERE ordenamiento = %s AND articulo = %s AND parte = %s", sobran
        )
        resumen.chunks_borrados = len(sobran)

        # 3. Todo lo demás se inserta o se actualiza.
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
                    _vector(vectores.get(k)),
                    c.ultima_reforma,
                    c.hash,
                    c.derogado,
                )
                for k, c in nuevos.items()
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


def cargar(
    conn: Conexion,
    documentos: Sequence[Documento],
    embedder: Embedder | None,
    *,
    reembeber: bool = False,
) -> Resumen:
    """Deja la base igual a `documentos`, en una sola transacción.

    1. Chunks: se comparan por hash con lo que ya está; solo lo nuevo o cambiado pasa
       por Voyage. Sin `embedder` se cargan sin vector (y se embeben en otra corrida).
    2. Aristas: se reemplazan las de estos ordenamientos. Las internas cuyo artículo
       destino no existe se descartan; las externas crean su ordenamiento 'externa'.
    Si algo falla a medio camino, no queda nada a medias.
    """
    resumen = Resumen()
    with conn.transaction():
        _cargar_chunks(conn, documentos, embedder, reembeber, resumen)
        _cargar_aristas(conn, documentos, resumen)
    return resumen
