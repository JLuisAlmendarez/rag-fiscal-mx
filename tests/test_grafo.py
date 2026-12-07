"""El grafo del agente con un LLM falso que sigue un guion y herramientas falsas: sin red."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import cast

import pytest

from app.agente import (
    Estado,
    Grafo,
    InicioNodo,
    Limites,
    construir_grafo,
    dibujar_grafo,
    estado_inicial,
    respuesta_final,
)
from app.agente.grafo import (
    AVISO_NO_EJECUTADA,
    INSTRUCCION_CIERRE,
    MENSAJE_TOPE,
    Reemplazar,
    acumular,
    crear_memoria,
    recortar,
)
from app.llm import (
    BloqueOpaco,
    Evento,
    Fin,
    FragmentoTexto,
    Herramienta,
    LlamadaHerramienta,
    Mensaje,
    Respuesta,
    ResultadoHerramienta,
    Texto,
    Uso,
)
from app.tools.base import Ejecutor, HerramientaError

BUSCAR = Herramienta("buscar", "Busca.", {"type": "object"})


def texto(t: str, costo: float = 0.001) -> Respuesta:
    return Respuesta(
        Mensaje("asistente", (Texto(t),)), "fin", Uso(entrada=10, salida=5), costo, "falso"
    )


def pide(*consultas: str, costo: float = 0.001) -> Respuesta:
    llamadas = tuple(LlamadaHerramienta(f"tu_{c}", "buscar", {"consulta": c}) for c in consultas)
    return Respuesta(
        Mensaje("asistente", llamadas), "herramientas", Uso(entrada=10, salida=5), costo, "falso"
    )


@dataclass
class LLMFalso:
    """Responde en orden las respuestas del guion y guarda con qué se le llamó."""

    guion: list[Respuesta]
    llamadas: list[tuple[list[Mensaje], bool]] = field(default_factory=lambda: [])

    @property
    def modelo(self) -> str:
        return "falso"

    async def chat(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        max_tokens: int | None = None,
        usar_herramientas: bool = True,
    ) -> Respuesta:
        self.llamadas.append((list(mensajes), usar_herramientas))
        return self.guion.pop(0)

    async def chat_stream(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        max_tokens: int | None = None,
        usar_herramientas: bool = True,
    ) -> AsyncIterator[Evento]:
        r = await self.chat(
            sistema=sistema,
            mensajes=mensajes,
            herramientas=herramientas,
            max_tokens=max_tokens,
            usar_herramientas=usar_herramientas,
        )
        for palabra in r.texto.split(" ") if r.texto else []:
            yield FragmentoTexto(palabra + " ")
        yield Fin(r)


@dataclass
class BuscarFalso:
    consultas: list[str] = field(default_factory=lambda: [])

    async def __call__(self, argumentos: dict[str, object]) -> str:
        consulta = str(argumentos["consulta"])
        self.consultas.append(consulta)
        return f"[LISR 1] resultado de {consulta}"


def correr(llm: LLMFalso, buscar: Ejecutor | None = None, limites: Limites | None = None) -> Estado:
    grafo = construir_grafo(llm, [(BUSCAR, buscar or BuscarFalso())], "sistema", limites)
    final = asyncio.run(grafo.ainvoke(estado_inicial("¿Pregunta?")))  # pyright: ignore[reportUnknownMemberType]
    return cast("Estado", final)


def test_sin_herramientas_responde_y_termina() -> None:
    llm = LLMFalso([texto("Respuesta directa.")])
    final = correr(llm)

    assert respuesta_final(final) == "Respuesta directa."
    assert final["llamadas"] == 0
    assert final["cierre"] is None
    assert len(llm.llamadas) == 1


def test_pide_buscar_ejecuta_y_responde() -> None:
    llm = LLMFalso([pide("tasa IVA", costo=0.002), texto("16% según LIVA 1.", costo=0.003)])
    buscar = BuscarFalso()
    final = correr(llm, buscar)

    assert buscar.consultas == ["tasa IVA"]
    assert respuesta_final(final) == "16% según LIVA 1."
    assert final["llamadas"] == 1
    assert final["costo_usd"] == pytest.approx(0.005)
    assert final["uso"] == Uso(entrada=20, salida=10)
    roles = [m.rol for m in final["mensajes"]]
    assert roles == ["usuario", "asistente", "usuario", "asistente"]
    [resultado] = final["mensajes"][2].bloques
    assert resultado == ResultadoHerramienta("tu_tasa IVA", "[LISR 1] resultado de tasa IVA")


def test_llamadas_en_paralelo_se_ejecutan_y_cuentan_cada_una() -> None:
    llm = LLMFalso([pide("a", "b"), texto("listo")])
    buscar = BuscarFalso()
    final = correr(llm, buscar)

    assert sorted(buscar.consultas) == ["a", "b"]
    assert final["llamadas"] == 2  # llamadas, no vueltas


def test_limite_de_llamadas_cierra_con_respuesta_sin_herramientas() -> None:
    llm = LLMFalso([pide("a"), pide("b"), pide("c"), texto("Con lo encontrado: ...")])
    buscar = BuscarFalso()
    final = correr(llm, buscar, Limites(max_llamadas=2))

    assert buscar.consultas == ["a", "b"]  # la tercera no se ejecutó
    assert final["cierre"] == "limite_llamadas"
    assert respuesta_final(final) == "Con lo encontrado: ..."
    mensajes, usar = llm.llamadas[-1]
    assert usar is False  # la respuesta final no puede pedir herramientas
    aviso = mensajes[-1]
    assert aviso.bloques[0] == ResultadoHerramienta("tu_c", AVISO_NO_EJECUTADA, es_error=True)
    assert isinstance(aviso.bloques[-1], Texto)


def test_pedir_varias_que_pasan_el_limite_no_ejecuta_ninguna() -> None:
    llm = LLMFalso([pide("a", "b", "c"), texto("Sin buscar.")])
    buscar = BuscarFalso()
    final = correr(llm, buscar, Limites(max_llamadas=2))

    assert buscar.consultas == []
    assert final["cierre"] == "limite_llamadas"


def test_tope_de_gasto_cierra_sin_gastar_mas() -> None:
    llm = LLMFalso([pide("a", costo=0.02)])
    buscar = BuscarFalso()
    final = correr(llm, buscar, Limites(tope_usd=0.01))

    assert final["cierre"] == "tope_gasto"
    assert respuesta_final(final) == MENSAJE_TOPE
    assert len(llm.llamadas) == 1  # no hubo llamada de cierre
    assert buscar.consultas == []
    assert final["costo_usd"] == pytest.approx(0.02)


def test_error_recuperable_se_le_informa_al_modelo() -> None:
    async def falla(argumentos: dict[str, object]) -> str:
        raise HerramientaError("Voyage no respondió.")

    llm = LLMFalso([pide("a"), texto("No pude buscar.")])
    final = correr(llm, falla)

    [resultado] = final["mensajes"][2].bloques
    assert resultado == ResultadoHerramienta("tu_a", "Voyage no respondió.", es_error=True)
    assert respuesta_final(final) == "No pude buscar."


def test_herramienta_desconocida() -> None:
    otra = Respuesta(
        Mensaje("asistente", (LlamadaHerramienta("x", "no_existe", {}),)),
        "herramientas",
        Uso(),
        0.0,
        "falso",
    )
    final = correr(LLMFalso([otra, texto("ok")]))

    [resultado] = final["mensajes"][2].bloques
    assert isinstance(resultado, ResultadoHerramienta)
    assert resultado.es_error


def test_otros_errores_detienen_la_pregunta() -> None:
    async def rota(argumentos: dict[str, object]) -> str:
        raise RuntimeError("llave inválida")

    with pytest.raises(RuntimeError):
        correr(LLMFalso([pide("a"), texto("nunca")]), rota)


def test_la_forma_del_grafo() -> None:
    grafo = construir_grafo(LLMFalso([]), [(BUSCAR, BuscarFalso())], "sistema")
    dibujo = grafo.get_graph()
    nodos = {"__start__", "preparar", "agente", "herramientas", "cerrar", "__end__"}
    assert set(dibujo.nodes) == nodos


def test_eventos_de_streaming() -> None:
    llm = LLMFalso([pide("a"), texto("Dice LIVA 1.")])
    grafo = construir_grafo(llm, [(BUSCAR, BuscarFalso())], "sistema")

    async def eventos() -> list[object]:
        flujo = grafo.astream(estado_inicial("¿?"), stream_mode="custom")  # pyright: ignore[reportUnknownMemberType]
        return [e async for e in flujo]

    recibidos = asyncio.run(eventos())
    nodos = [e.nodo for e in recibidos if isinstance(e, InicioNodo)]
    texto_recibido = "".join(e.texto for e in recibidos if isinstance(e, FragmentoTexto))
    assert nodos == ["agente", "herramientas", "agente"]
    assert texto_recibido.strip() == "Dice LIVA 1."


def test_dibujo_mermaid() -> None:
    dibujo = dibujar_grafo()
    for nodo in ("agente", "herramientas", "cerrar"):
        assert nodo in dibujo


# --- Memoria ------------------------------------------------------------------------


def test_acumular_suma_o_reemplaza() -> None:
    assert acumular(2, 3) == 5
    assert acumular(2, Reemplazar(0)) == 0
    assert acumular(Uso(1, 0, 0, 1), Uso(1, 0, 0, 1)) == Uso(2, 0, 0, 2)
    assert acumular([1], Reemplazar([9])) == [9]


def _asistente(*bloques: object) -> Mensaje:
    return Mensaje("asistente", cast("tuple[Texto, ...]", bloques))


def test_recortar_deja_solo_preguntas_y_respuestas_finales() -> None:
    llamada = LlamadaHerramienta("t1", "buscar", {"consulta": "x"})
    historial = [
        Mensaje.usuario("P1"),
        _asistente(Texto("Busco."), llamada),  # pide herramientas: fuera
        Mensaje.resultados([ResultadoHerramienta("t1", "[LISR 1] mucho texto")]),  # fuera
        _asistente(BloqueOpaco("anthropic", {"type": "thinking"}), Texto("R1")),  # sin razonar
        Mensaje.usuario("P2"),  # falló a medias: sin respuesta final, se descarta
        Mensaje.usuario("P3"),
        _asistente(llamada),
        Mensaje("usuario", (ResultadoHerramienta("t1", "no", True), Texto(INSTRUCCION_CIERRE))),
        _asistente(Texto("R3")),
        Mensaje.usuario("P4"),  # la pregunta nueva
    ]
    assert recortar(historial, 6) == [
        Mensaje.usuario("P1"),
        _asistente(Texto("R1")),
        Mensaje.usuario("P3"),
        _asistente(Texto("R3")),
        Mensaje.usuario("P4"),
    ]
    assert recortar(historial, 1) == [
        Mensaje.usuario("P3"),
        _asistente(Texto("R3")),
        Mensaje.usuario("P4"),
    ]
    assert recortar(historial, 0) == [Mensaje.usuario("P4")]
    assert recortar([Mensaje.usuario("P")], 6) == [Mensaje.usuario("P")]


def _chat(grafo: Grafo, *preguntas: str) -> list[Estado]:
    """Varias preguntas en el mismo hilo, como en Chainlit."""

    # El config va literal en la llamada para que Pyright lo lea como RunnableConfig sin
    # importar langchain_core (lo trae LangGraph por dentro; no es dependencia nuestra).
    async def correr_todas() -> list[Estado]:
        finales: list[Estado] = []
        for p in preguntas:
            final = await grafo.ainvoke(  # pyright: ignore[reportUnknownMemberType]
                estado_inicial(p), {"configurable": {"thread_id": "chat-1"}}, durability="exit"
            )
            finales.append(cast("Estado", final))
        return finales

    return asyncio.run(correr_todas())


def test_la_memoria_recuerda_turnos_sin_herramientas_y_limites_por_pregunta() -> None:
    llm = LLMFalso([pide("a"), texto("R1", 0.01), pide("b"), texto("R2", 0.01)])
    buscar = BuscarFalso()
    grafo = construir_grafo(
        llm, [(BUSCAR, buscar)], "sistema", Limites(max_llamadas=1), crear_memoria()
    )
    primera, segunda = _chat(grafo, "P1", "P2")

    # Lo que vio Claude en la primera llamada de la segunda pregunta: el turno anterior sin
    # herramientas, y la pregunta nueva.
    vistos, _ = llm.llamadas[2]
    assert vistos == [Mensaje.usuario("P1"), _asistente(Texto("R1")), Mensaje.usuario("P2")]
    assert respuesta_final(segunda) == "R2"
    # Con max_llamadas=1, la segunda pregunta no se cerró por límite: los contadores
    # empezaron de cero.
    assert (primera["llamadas"], segunda["llamadas"]) == (1, 1)
    assert segunda["cierre"] is None
    assert segunda["costo_usd"] == pytest.approx(0.011)  # solo la segunda pregunta
    assert buscar.consultas == ["a", "b"]


def test_la_memoria_respeta_turnos_memoria() -> None:
    llm = LLMFalso([texto("R1"), texto("R2"), texto("R3")])
    limites = Limites(turnos_memoria=1)
    grafo = construir_grafo(llm, [(BUSCAR, BuscarFalso())], "sistema", limites, crear_memoria())
    _chat(grafo, "P1", "P2", "P3")
    vistos, _ = llm.llamadas[2]
    assert vistos == [Mensaje.usuario("P2"), _asistente(Texto("R2")), Mensaje.usuario("P3")]


def test_hilos_distintos_no_se_mezclan() -> None:
    llm = LLMFalso([texto("R1"), texto("R2")])
    grafo = construir_grafo(llm, [(BUSCAR, BuscarFalso())], "sistema", None, crear_memoria())

    async def dos_chats() -> None:
        for hilo, p in (("a", "P1"), ("b", "P2")):
            await grafo.ainvoke(estado_inicial(p), {"configurable": {"thread_id": hilo}})  # pyright: ignore[reportUnknownMemberType]

    asyncio.run(dos_chats())
    assert llm.llamadas[1][0] == [Mensaje.usuario("P2")]


def test_el_checkpointer_guarda_nuestros_tipos_sin_avisos(caplog: pytest.LogCaptureFixture) -> None:
    # Cada tipo que va en el estado debe estar en TIPOS_GUARDABLES: si falta, LangGraph avisa
    # hoy y lo bloqueará en una versión futura.
    serde = crear_memoria().serde
    estado = [
        _asistente(
            Texto("t"),
            LlamadaHerramienta("1", "buscar", {"consulta": "x"}),
            BloqueOpaco("anthropic", {"type": "thinking"}),
        ),
        Mensaje.resultados([ResultadoHerramienta("1", "r")]),
        Uso(1, 2, 3, 4),
        Reemplazar(0),
    ]
    leido = serde.loads_typed(serde.dumps_typed(estado))
    assert "unregistered" not in caplog.text
    assert leido[2] == Uso(1, 2, 3, 4)
