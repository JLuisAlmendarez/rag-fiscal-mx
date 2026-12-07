"""El grafo del agente con un LLM falso que sigue un guion y herramientas falsas: sin red."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import cast

import pytest

from app.agente import (
    Estado,
    InicioNodo,
    Limites,
    construir_grafo,
    dibujar_grafo,
    estado_inicial,
    respuesta_final,
)
from app.agente.grafo import AVISO_NO_EJECUTADA, MENSAJE_TOPE
from app.llm import (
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
    assert set(dibujo.nodes) == {"__start__", "agente", "herramientas", "cerrar", "__end__"}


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
