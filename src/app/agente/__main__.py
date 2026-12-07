"""Pregúntale al agente desde la terminal y mira cada paso del grafo.

Uso: make agente P="¿Cuál es el plazo para la devolución del IVA?"
     (o: uv run python -m app.agente "…")

Necesita Postgres con los datos ingestados, ANTHROPIC_API_KEY y VOYAGE_API_KEY.
Con Haiku, una pregunta cuesta del orden de una décima de centavo.
"""

import argparse
import asyncio
import re
import sys
from typing import cast

import psycopg

from app.agente.grafo import Estado, Limites, construir_grafo, estado_inicial, respuesta_final
from app.agente.prompt import SISTEMA
from app.busqueda import VoyageReranker
from app.config import Settings, get_settings
from app.ingest.embeddings import VoyageEmbedder
from app.llm import LlamadaHerramienta, LLMError, Mensaje, ResultadoHerramienta, crear_llm
from app.tools.buscar import HERRAMIENTA as BUSCAR
from app.tools.buscar import Buscador

_REFERENCIA = re.compile(r"^\[([^\]]+)\]", re.MULTILINE)


def _paso(nodo: str, cambio: dict[str, object]) -> None:
    """Imprime lo que hizo un nodo a partir de lo que agregó al estado."""
    for m in cast("list[Mensaje]", cambio.get("mensajes", [])):
        for b in m.bloques:
            if isinstance(b, LlamadaHerramienta):
                print(f"  [{nodo}] pide {b.nombre}({dict(b.argumentos)})")
            elif isinstance(b, ResultadoHerramienta):
                if b.es_error:
                    print(f"  [{nodo}] error: {b.contenido}")
                else:
                    refs = ", ".join(dict.fromkeys(_REFERENCIA.findall(b.contenido)))
                    print(f"  [{nodo}] trajo: {refs or 'sin resultados'}")
    if cierre := cambio.get("cierre"):
        print(f"  [{nodo}] se cerró por {cierre}")


async def preguntar(pregunta: str, settings: Settings) -> int:
    llave_voyage = settings.voyage_api_key.get_secret_value() if settings.voyage_api_key else ""
    if not llave_voyage:
        print("Falta VOYAGE_API_KEY en .env.", file=sys.stderr)
        return 1
    llm = crear_llm(settings)
    with psycopg.connect(settings.database_url) as conn:
        buscador = Buscador(
            conn,
            VoyageEmbedder(llave_voyage, settings.voyage_model, settings.embedding_dim),
            VoyageReranker(llave_voyage, settings.voyage_rerank_model),
            candidatos=settings.rerank_candidates,
            k=settings.rerank_top_k,
        )
        limites = Limites(settings.max_tool_calls, settings.tope_pregunta_usd)
        grafo = construir_grafo(llm, [(BUSCAR, buscador)], SISTEMA, limites)

        print(f"Pregunta: {pregunta}\nModelo: {llm.modelo}\n")
        final = estado_inicial(pregunta)
        # "updates": lo que agrega cada nodo (para ver los pasos); "values": el estado completo.
        flujo = grafo.astream(final, stream_mode=["updates", "values"])  # pyright: ignore[reportUnknownMemberType]
        async for modo, datos in flujo:
            if modo == "updates":
                for nodo, cambio in cast("dict[str, dict[str, object]]", datos).items():
                    _paso(nodo, cambio)
            else:
                final = cast("Estado", datos)

    u = final["uso"]
    print(f"\n{respuesta_final(final).strip()}\n")
    print(
        f"llamadas a herramientas: {final['llamadas']} · costo: {final['costo_usd']:.5f} USD · "
        f"tokens: entrada={u.entrada} cache_escritura={u.cache_escritura} "
        f"cache_lectura={u.cache_lectura} salida={u.salida}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.agente", description=__doc__)
    parser.add_argument("pregunta", help="la pregunta, entre comillas")
    args = parser.parse_args(argv)
    try:
        return asyncio.run(preguntar(args.pregunta, get_settings()))
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
