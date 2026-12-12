"""El agente como grafo de LangGraph.

    START → preparar → agente ─┬─ no pidió herramientas ──────────→ END
                               ├─ pidió, dentro de los límites ──→ herramientas → agente
                               └─ pidió, pero pasaría un límite ──→ cerrar → END

Memoria (opcional, con checkpointer): el estado de cada hilo (`thread_id`) se guarda al
terminar la pregunta, y la siguiente llega con la pregunta nueva agregada al historial.
`preparar` recorta ese historial antes de llamar a Claude: de los turnos anteriores deja
solo la pregunta y la respuesta final (sin llamadas a herramientas, sus resultados ni el
razonamiento, que son miles de tokens por turno) y solo los últimos `turnos_memoria`.
También reinicia los contadores: los límites son por pregunta, no por chat. Sin
checkpointer (terminal, evals) el historial es solo la pregunta y `preparar` no cambia nada.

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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol, Self, TypedDict, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.llm import (
    BloqueOpaco,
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


class Sumable(Protocol):
    def __add__(self, otro: Self, /) -> Self: ...


@dataclass(frozen=True)
class Reemplazar[T]:
    """Escritura que sustituye el valor de un canal en lugar de sumarse a él."""

    valor: T


def acumular[T: Sumable](actual: T, nuevo: "T | Reemplazar[T]") -> T:
    """Reductor: suma lo nuevo a lo anterior, salvo que llegue `Reemplazar`."""
    if isinstance(nuevo, Reemplazar):
        return nuevo.valor
    return actual + nuevo


class Estado(TypedDict):
    # Cada nodo regresa solo lo nuevo; el reductor lo agrega a lo anterior. `preparar`
    # reemplaza en lugar de sumar al empezar cada pregunta.
    mensajes: Annotated[list[Mensaje], acumular]
    llamadas: Annotated[int, acumular]  # llamadas a herramientas en esta pregunta
    costo_usd: Annotated[float, acumular]
    uso: Annotated[Uso, acumular]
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
    turnos_memoria: int = 6  # turnos anteriores que se le mandan a Claude


def recortar(mensajes: Sequence[Mensaje], turnos: int) -> list[Mensaje]:
    """El historial que ve Claude: los últimos `turnos` pares pregunta-respuesta final, sin
    herramientas ni razonamiento, y al final la pregunta nueva (el último mensaje).

    Un turno sin respuesta final (falló a medias) se descarta: la API necesita que los
    mensajes alternen entre usuario y asistente.
    """
    pares: list[tuple[Mensaje, Mensaje]] = []
    pregunta: Mensaje | None = None
    for m in mensajes[:-1]:
        textos = tuple(b for b in m.bloques if isinstance(b, Texto))
        solo_texto = textos and all(isinstance(b, Texto | BloqueOpaco) for b in m.bloques)
        if not solo_texto:
            continue  # pide herramientas, trae resultados o es el aviso de cierre
        if m.rol == "usuario":
            pregunta = Mensaje("usuario", textos)
        elif pregunta is not None:
            pares.append((pregunta, Mensaje("asistente", textos)))
            pregunta = None
    recientes = pares[-turnos:] if turnos > 0 else []
    return [*(m for par in recientes for m in par), mensajes[-1]]


# Tipos que el checkpointer puede reconstruir al leer un estado guardado. LangGraph pide la
# lista explícita: reconstruir cualquier clase de un checkpoint sería ejecutar código ajeno.
TIPOS_GUARDABLES = [
    ("app.llm.tipos", nombre)
    for nombre in (
        "Mensaje",
        "Texto",
        "LlamadaHerramienta",
        "ResultadoHerramienta",
        "BloqueOpaco",
        "Uso",
    )
] + [("app.agente.grafo", "Reemplazar")]


def crear_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=TIPOS_GUARDABLES)


def crear_memoria() -> InMemorySaver:
    """Checkpointer en memoria del proceso, para los tests. Chainlit y la API usan el de
    Postgres (app/agente/memoria.py)."""
    return InMemorySaver(serde=crear_serde())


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
    memoria: BaseCheckpointSaver[str] | None = None,
) -> "Grafo":
    """El grafo compilado. `herramientas`: cada definición con la función que la ejecuta.

    Con `memoria`, quien lo corre pasa `config={"configurable": {"thread_id": ...}}`.
    """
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
        respuesta: Respuesta | None = None
        # Se consume hasta el final (sin `return` adentro del ciclo): así el generador del
        # LLM cierra en orden, y con él lo que abrió (la traza de Langfuse, por ejemplo).
        async for evento in flujo:
            if isinstance(evento, Fin):
                respuesta = evento.respuesta
            else:
                escribir(evento)  # FragmentoTexto
        if respuesta is None:
            raise LLMError("El stream terminó sin respuesta final.")
        return respuesta

    async def preparar(state: Estado) -> dict[str, object]:
        historial = recortar(state["mensajes"], limites.turnos_memoria)
        return {
            "mensajes": Reemplazar(historial),
            "llamadas": Reemplazar(0),
            "costo_usd": Reemplazar(0.0),
            "uso": Reemplazar(Uso()),
            "cierre": None,
        }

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
    g.add_node("preparar", preparar)  # pyright: ignore[reportUnknownMemberType]
    g.add_node("agente", agente)  # pyright: ignore[reportUnknownMemberType]
    g.add_node("herramientas", herramientas_nodo)  # pyright: ignore[reportUnknownMemberType]
    g.add_node("cerrar", cerrar)  # pyright: ignore[reportUnknownMemberType]
    g.add_edge(START, "preparar")
    g.add_edge("preparar", "agente")
    g.add_conditional_edges(
        "agente", siguiente, {"herramientas": "herramientas", "cerrar": "cerrar", "fin": END}
    )
    g.add_edge("herramientas", "agente")
    g.add_edge("cerrar", END)
    # Respaldo: si la cuenta de llamadas fallara, LangGraph corta el ciclo de todos modos.
    # Cada vuelta son 2 pasos (agente + herramientas), más preparar, el cierre y holgura.
    compilado = g.compile(checkpointer=memoria)  # pyright: ignore[reportUnknownMemberType]
    return compilado.with_config(recursion_limit=2 * limites.max_llamadas + 7)


def dibujar_grafo() -> str:
    """El diagrama Mermaid del grafo, generado del mismo código que corre."""
    # Dibujar no ejecuta nodos: no hace falta un LLM ni herramientas reales.
    grafo = construir_grafo(cast("ClienteLLM", None), [], "")
    return grafo.get_graph().draw_mermaid()
