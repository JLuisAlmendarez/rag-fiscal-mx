"""Ingesta completa: `uv run python -m app.ingest` (o `make ingest`).

Lee los siete PDFs de data/ (seis normas y la RMF), los convierte en chunks y aristas,
embebe con Voyage lo nuevo o cambiado y lo carga a Postgres. Correrla dos veces seguidas no
gasta tokens.
"""

import argparse
import sys

import psycopg
import voyageai.error

from app.config import get_settings
from app.ingest.carga import TopeExcedidoError, cargar
from app.ingest.embeddings import Embedder, VoyageEmbedder
from app.ingest.imagenes import ImagenError, cargar_imagenes
from app.ingest.tuberia import ARCHIVOS, IMAGENES, procesar


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ingest", description=__doc__)
    parser.add_argument("--solo", nargs="+", choices=list(ARCHIVOS), help="solo estas normas")
    parser.add_argument(
        "--sin-embeddings", action="store_true", help="carga sin llamar a Voyage (sin vectores)"
    )
    parser.add_argument(
        "--reembeber",
        action="store_true",
        help="embebe todo de nuevo (p. ej. al cambiar de modelo)",
    )
    parser.add_argument(
        "--sin-tope",
        action="store_true",
        help="ignora EMBEDDING_TOPE_TOKENS (el máximo de tokens de Voyage por corrida)",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    claves: list[str] = args.solo or list(ARCHIVOS)

    faltan = [str(ARCHIVOS[c]) for c in claves if not ARCHIVOS[c].exists()]
    if faltan:
        print("Faltan PDFs:\n  " + "\n  ".join(faltan), file=sys.stderr)
        return 1

    embedder: Embedder | None = None
    voyage: VoyageEmbedder | None = None
    if not args.sin_embeddings:
        if settings.voyage_api_key is None:
            print("Falta VOYAGE_API_KEY en .env (o usa --sin-embeddings).", file=sys.stderr)
            return 1
        voyage = VoyageEmbedder(
            settings.voyage_api_key.get_secret_value(),
            settings.voyage_model,
            settings.embedding_dim,
        )
        embedder = voyage

    imagenes = cargar_imagenes(IMAGENES)
    if pendientes := [i.id for i in imagenes if not i.verificado]:
        print(f"Aviso: {len(pendientes)} transcripciones sin verificar en {IMAGENES.name}.")

    try:
        documentos = [procesar(c, ARCHIVOS[c], imagenes, settings.chunk_max_tokens) for c in claves]
    except ImagenError as e:
        print(f"Error en {IMAGENES.name}: {e}", file=sys.stderr)
        return 1
    for d in documentos:
        print(
            f"{d.clave:6} {len(d.articulos):4} artículos  {len(d.chunks):4} chunks"
            f"  {len(d.referencias):4} aristas"
        )

    tope = None if args.sin_tope else settings.embedding_tope_tokens
    # autocommit: cada lote de vectores se guarda en cuanto llega (ver carga.py).
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        try:
            r = cargar(conn, documentos, embedder, reembeber=args.reembeber, tope_tokens=tope)
        except TopeExcedidoError as e:
            print(
                f"Tope: {e}. Chunks y aristas ya están cargados, sin llamar a Voyage.\n"
                "Si el gasto es esperado, corre de nuevo con --sin-tope.",
                file=sys.stderr,
            )
            return 1
        except voyageai.error.VoyageError as e:
            print(
                f"Voyage falló: {e}\nLos lotes que alcanzaron a llegar quedaron guardados; "
                "la siguiente corrida solo pide lo que falta.",
                file=sys.stderr,
            )
            return 1

    print(
        f"Chunks: {r.chunks_nuevos} nuevos, {r.chunks_cambiados} cambiados, "
        f"{r.chunks_iguales} iguales, {r.chunks_borrados} borrados."
    )
    if voyage:
        print(
            f"Embebidos: {r.embebidos} (estimado {r.tokens_estimados:,} tokens; "
            f"Voyage reportó {voyage.tokens_usados:,})."
        )
    if r.sin_vector:
        print(f"Pendientes de embeber: {r.sin_vector} (se embeben con `make ingest`).")
    print(
        f"Aristas: {r.aristas_internas} internas, {r.aristas_externas} externas, "
        f"{r.aristas_descartadas} descartadas (destino inexistente)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
