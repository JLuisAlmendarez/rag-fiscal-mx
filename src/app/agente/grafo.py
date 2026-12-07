"""El agente como grafo de LangGraph.

    START → agente ─┬─ no pidió herramientas ──────────→ END
                    ├─ pidió, dentro de los límites ──→ herramientas → agente
                    └─ pidió, pero pasaría un límite ──→ cerrar → END

Límites por pregunta (la arista condicional los revisa antes de ejecutar nada):

- `max_llamadas` cuenta LLAMADAS a herramientas, no vueltas: Claude puede pedir varias en
  un mismo turno, y contar turnos dejaría pasar 5 turnos x N llamadas.
- `tope_usd` corta si el costo acumulado de la pregunta ya lo alcanzó.

`cerrar` responde las llamadas pendientes con un aviso (la API exige un resultado por cada
llamada) y, si fue por límite de llamadas, pide a Claude una respuesta final sin
herramientas. Si fue por tope de gasto no gasta más: da un mensaje fijo.

Streaming: los nodos emiten eventos `custom` de LangGraph (`InicioNodo` al empezar y
`FragmentoTexto` conforme Claude escribe). Quien corre el grafo con
`stream_mode=["custom", ...]` los recibe (Chainlit); con `ainvoke` no cuestan nada.
"""

import asyncio
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict, cast

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.llm import (
    ClienteLLM,
    Fin,
    Herramienta,
    LlamadaHerramienta,
    LLMError,
    Mensaje,
    Respuesta,
    ResultadoHerramienta,
    Texto,
    Uso,
)
from app.tools.base import Ejecutor, HerramientaError

type Cierre = Literal["limite_llamadas", "tope_gasto"]

AVISO_NO_EJECUTADA = "No se ejecutó: se alcanzó el límite de búsquedas de esta pregunta."
INSTRUCCION_CIERRE = (
    "Ya no puedes buscar más. Responde ahora con lo que encontraste; si no alcanza para "
    "contestar, dilo."
)
MENSAJE_TOPE = (
    "No pude terminar de responder esta pregunta: se alcanzó el límite de gasto por "
    "pregunta. Intenta reformularla de forma más concreta."
)


class Estado(TypedDict):
    # Cada nodo regresa solo lo nuevo; el reductor (operator.add) lo agrega a lo anterior.
    mensajes: Annotated[list[Mensaje], operator.add]
    llamadas: Annotated[int, operator.add]  # llamadas a herramientas en esta pregunta
    costo_usd: Annotated[float, operator.add]
    uso: Annotated[Uso, operator.add]
    cierre: Cierre | None  # sin reductor: el último valor gana


type Grafo = CompiledStateGraph[Estado, None, Estado, Estado]


def estado_inicial(pregunta: str) -> Estado:
    return {
        "mensajes": [Mensaje.usuario(pregunta)],
        "llamadas": 0,
        "costo_usd": 0.0,
        "uso": Uso(),
        "cierre": None,
    }


def respuesta_final(estado: Estado) -> str:
    """El texto del último turno del asistente: lo que se le muestra al usuario."""
    ultimo = estado["mensajes"][-1]
    return "".join(b.texto for b in ultimo.bloques if isinstance(b, Texto))


@dataclass(frozen=True)
class InicioNodo:
    """Evento de streaming: el nodo `nodo` empezó a ejecutarse."""

    nodo: str


@dataclass(frozen=True)
class Limites:
    max_llamadas: int = 5
    tope_usd: float = 0.05


def _pedidas(estado: Estado) -> tuple[LlamadaHerramienta, ...]:
    ultimo = estado["mensajes"][-1]
    if ultimo.rol != "asistente":
        return ()
    return tuple(b for b in ultimo.bloques if isinstance(b, LlamadaHerramienta))


def _motivo_cierre(estado: Estado, limites: Limites) -> Cierre | None:
    if estado["costo_usd"] >= limites.tope_usd:
        return "tope_gasto"
    if estado["llamadas"] + len(_pedidas(estado)) > limites.max_llamadas:
        return "limite_llamadas"
    return None


def construir_grafo(
    llm: ClienteLLM,
    herramientas: Sequence[tuple[Herramienta, Ejecutor]],
    sistema: str,
    limites: Limites | None = None,
) -> "Grafo":
    """El grafo compilado. `herramientas`: cada definición con la función que la ejecuta."""
    limites = limites or Limites()
    definiciones = tuple(h for h, _ in herramientas)  # orden fijo: si cambia, se rompe la caché
    ejecutores = {h.nombre: f for h, f in herramientas}

    def contabilizar(r: Respuesta) -> dict[str, object]:
        return {"mensajes": [r.mensaje], "costo_usd": r.costo_usd, "uso": r.uso}

    # Los nodos reciben el estado en un parámetro que debe llamarse `state`: así lo exigen
    # los tipos de LangGraph para reconocer la firma del nodo.
    async def llamar(mensajes: Sequence[Mensaje], usar: bool = True) -> Respuesta:
        """Llama a Claude en streaming y reenvía cada fragmento de texto como evento."""
        escribir = get_stream_writer()
        flujo = llm.chat_stream(
            sistema=sistema, mensajes=mensajes, herramientas=definiciones, usar_herramientas=usar
        )
        async for evento in flujo:
            if isinstance(evento, Fin):
                return evento.respuesta
            escribir(evento)  # FragmentoTexto
        raise LLMError("El stream terminó sin respuesta final.")

    async def agente(state: Estado) -> dict[str, object]:
        get_stream_writer()(InicioNodo("agente"))
        return contabilizar(await llamar(state["mensajes"]))

    async def ejecutar(llamada: LlamadaHerramienta) -> ResultadoHerramienta:
        ejecutor = ejecutores.get(llamada.nombre)
        if ejecutor is None:
            return ResultadoHerramienta(
                llamada.id, f"No existe la herramienta {llamada.nombre!r}.", True
            )
        try:
            return ResultadoHerramienta(llamada.id, await ejecutor(dict(llamada.argumentos)))
        except HerramientaError as e:
            return ResultadoHerramienta(llamada.id, str(e), es_error=True)

    async def herramientas_nodo(state: Estado) -> dict[str, object]:
        get_stream_writer()(InicioNodo("herramientas"))
        pedidas = _pedidas(state)
        resultados = await asyncio.gather(*(ejecutar(p) for p in pedidas))
        return {"mensajes": [Mensaje.resultados(resultados)], "llamadas": len(pedidas)}

    async def cerrar(state: Estado) -> dict[str, object]:
        get_stream_writer()(InicioNodo("cerrar"))
        motivo = _motivo_cierre(state, limites)
        pendientes: Sequence[ResultadoHerramienta] = [
            ResultadoHerramienta(p.id, AVISO_NO_EJECUTADA, es_error=True) for p in _pedidas(state)
        ]
        if motivo == "tope_gasto":
            fijo = Mensaje("asistente", (Texto(MENSAJE_TOPE),))
            return {"mensajes": [Mensaje.resultados(pendientes), fijo], "cierre": motivo}
        aviso = Mensaje("usuario", (*pendientes, Texto(INSTRUCCION_CIERRE)))
        r = await llamar([*state["mensajes"], aviso], usar=False)
        return {**contabilizar(r), "mensajes": [aviso, r.mensaje], "cierre": motivo}

    def siguiente(state: Estado) -> Literal["herramientas", "cerrar", "fin"]:
        if not _pedidas(state):
            return "fin"
        return "cerrar" if _motivo_cierre(state, limites) else "herramientas"

    g = StateGraph(Estado)
    # LangGraph trae tipos genéricos sin resolver (CachePolicy[Unknown]...): Pyright strict
    # los marca como desconocidos aunque nuestro uso esté tipado.
    g.add_node("agente", agente)  # pyright: ignore[reportUnknownMemberType]
    g.add_node("herramientas", herramientas_nodo)  # pyright: ignore[reportUnknownMemberType]
    g.add_node("cerrar", cerrar)  # pyright: ignore[reportUnknownMemberType]
    g.add_edge(START, "agente")
    g.add_conditional_edges(
        "agente", siguiente, {"herramientas": "herramientas", "cerrar": "cerrar", "fin": END}
    )
    g.add_edge("herramientas", "agente")
    g.add_edge("cerrar", END)
    # Respaldo: si la cuenta de llamadas fallara, LangGraph corta el ciclo de todos modos.
    # Cada vuelta son 2 pasos (agente + herramientas), más el cierre y holgura.
    compilado = g.compile()  # pyright: ignore[reportUnknownMemberType]
    return compilado.with_config(recursion_limit=2 * limites.max_llamadas + 6)


def dibujar_grafo() -> str:
    """El diagrama Mermaid del grafo, generado del mismo código que corre."""
    # Dibujar no ejecuta nodos: no hace falta un LLM ni herramientas reales.
    grafo = construir_grafo(cast("ClienteLLM", None), [], "")
    return grafo.get_graph().draw_mermaid()
