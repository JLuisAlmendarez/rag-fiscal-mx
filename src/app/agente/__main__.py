"""Pregúntale al agente desde la terminal y mira cada paso del grafo.

Uso: make agente P="¿Cuál es el plazo para la devolución del IVA?"
     (o: uv run python -m app.agente "…")
     make grafo   (imprime el diagrama Mermaid del grafo; no necesita llaves)

Necesita Postgres con los datos ingestados, ANTHROPIC_API_KEY y VOYAGE_API_KEY.
Con Haiku, una pregunta cuesta del orden de una décima de centavo.
"""

import argparse
import asyncio
import sys
from typing import cast

from app.agente.fabrica import ConfiguracionAgenteError, conectar, crear_agente
from app.agente.grafo import Estado, dibujar_grafo, estado_inicial, respuesta_final
from app.config import Settings, get_settings
from app.llm import MODELOS, LlamadaHerramienta, LLMError, Mensaje, ResultadoHerramienta, crear_llm
from app.observabilidad import crear_observador
from app.tools.buscar import referencias


def _paso(nodo: str, cambio: dict[str, object]) -> None:
    """Imprime lo que hizo un nodo a partir de lo que agregó al estado."""
    if nodo == "preparar":  # sin memoria en la terminal: solo reinicia contadores
        return
    for m in cast("list[Mensaje]", cambio.get("mensajes", [])):
        for b in m.bloques:
            if isinstance(b, LlamadaHerramienta):
                print(f"  [{nodo}] pide {b.nombre}({dict(b.argumentos)})")
            elif isinstance(b, ResultadoHerramienta):
                if b.es_error:
                    print(f"  [{nodo}] error: {b.contenido}")
                else:
                    print(f"  [{nodo}] trajo: {', '.join(referencias(b.contenido)) or 'nada'}")
    if cierre := cambio.get("cierre"):
        print(f"  [{nodo}] se cerró por {cierre}")


async def preguntar(pregunta: str, settings: Settings, modelo: str | None = None) -> int:
    observador = crear_observador(settings)
    llm = crear_llm(settings, modelo)
    with (
        conectar(settings) as conn,
        observador.pregunta(
            pregunta, usuario=settings.usuario_local, etiquetas=["terminal"], modelo=llm.modelo
        ) as raiz,
    ):
        grafo = crear_agente(settings, conn, llm)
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
        raiz.cerrar(
            respuesta_final(final), llamadas=final["llamadas"], costo_usd=final["costo_usd"]
        )
    observador.vaciar()  # la terminal sale enseguida: lo pendiente se manda antes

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
    parser.add_argument("pregunta", nargs="?", help="la pregunta, entre comillas")
    parser.add_argument("--grafo", action="store_true", help="imprime el diagrama Mermaid")
    parser.add_argument(
        "--modelo",
        choices=[m.id for m in MODELOS],
        help="el modelo que responde (por omisión, ANTHROPIC_MODEL)",
    )
    args = parser.parse_args(argv)
    if args.grafo:
        print(dibujar_grafo())
        return 0
    if not args.pregunta:
        parser.error("falta la pregunta")
    try:
        return asyncio.run(preguntar(args.pregunta, get_settings(), args.modelo))
    except (LLMError, ConfiguracionAgenteError) as e:
        print(e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
