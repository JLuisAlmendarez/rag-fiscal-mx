"""Ingesta completa: `uv run python -m app.ingest` (o `make ingest`).

Lee los seis PDFs de data/, los convierte en chunks y aristas, embebe con Voyage lo
nuevo o cambiado y lo carga a Postgres. Correrla dos veces seguidas no gasta tokens.
"""

import argparse
import sys

import psycopg

from app.config import get_settings
from app.ingest.carga import cargar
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

    with psycopg.connect(settings.database_url) as conn:
        r = cargar(conn, documentos, embedder, reembeber=args.reembeber)

    print(
        f"Chunks: {r.chunks_nuevos} nuevos, {r.chunks_cambiados} cambiados, "
        f"{r.chunks_iguales} iguales, {r.chunks_borrados} borrados. Embebidos: {r.embebidos}"
        + (f" ({voyage.tokens_usados:,} tokens de Voyage)." if voyage else ".")
    )
    print(
        f"Aristas: {r.aristas_internas} internas, {r.aristas_externas} externas, "
        f"{r.aristas_descartadas} descartadas (destino inexistente)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
