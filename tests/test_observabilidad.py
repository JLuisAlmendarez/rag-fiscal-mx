"""Las trazas de Langfuse con un exportador en memoria (sin servidor) y el enmascarado."""

import asyncio
import json
import uuid
from typing import cast

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from app.agente import Estado, construir_grafo, estado_inicial, respuesta_final
from app.config import Settings
from app.llm import BloqueOpaco, LlamadaHerramienta, Mensaje, ResultadoHerramienta, Texto
from app.observabilidad import (
    LLMObservado,
    Observador,
    a_chatml,
    construir_observador,
    enmascarar,
    enmascarar_texto,
    llaves_langfuse,
    observar_herramienta,
)
from app.tools.base import HerramientaError
from tests.test_grafo import BUSCAR, BuscarFalso, LLMFalso, pide, texto

# --- Enmascarado --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("original", "enmascarado"),
    [
        ("Mi RFC es GODE561231GR8, ¿qué hago?", "Mi RFC es [RFC], ¿qué hago?"),
        ("RFC de la empresa: ABC010101AB1", "RFC de la empresa: [RFC]"),
        ("CURP GODE561231HDFRRN09", "CURP [CURP]"),
        ("escríbame a juan.perez@correo.com.mx", "escríbame a [CORREO]"),
        ("mi CLABE 012180001234567891", "mi CLABE [CLABE]"),
        ("tarjeta 4152 3138 1234 5678", "tarjeta [TARJETA]"),
        ("cel 55 1234 5678", "cel [TELÉFONO]"),
        ("tel. +52 5512345678", "tel. [TELÉFONO]"),
    ],
)
def test_enmascara_datos_personales(original: str, enmascarado: str) -> None:
    assert enmascarar_texto(original) == enmascarado


@pytest.mark.parametrize(
    "texto_legal",
    [
        "LISR 93, fracción XIX, inciso a)",
        "hasta 700,000 UDIS o $1,500,000.00",
        "750000 UDIS y 15000 pesos",
        "el 2026-12-07 a las 10:30",
        "RLISR 264, CFF 17-H Bis, LIVA 2-A",
        "tasa de 1.92% a 35% sobre $3,000,000.01",
    ],
)
def test_no_toca_el_texto_legal(texto_legal: str) -> None:
    assert enmascarar_texto(texto_legal) == texto_legal


def test_enmascarar_recorre_dicts_y_listas() -> None:
    datos = {"pregunta": "RFC GODE561231GR8", "otros": [1, {"correo": "a@b.mx"}], "n": None}
    assert enmascarar(data=datos) == {
        "pregunta": "RFC [RFC]",
        "otros": [1, {"correo": "[CORREO]"}],
        "n": None,
    }


# --- Llaves -------------------------------------------------------------------------


def _settings(publica: str | None, privada: str | None) -> Settings:
    return Settings(
        langfuse_public_key=publica,
        langfuse_secret_key=SecretStr(privada) if privada is not None else None,
    )


@pytest.mark.parametrize(
    ("publica", "privada", "activa"),
    [
        (None, None, False),
        ("GENERAR_PK", "GENERAR_SK", False),  # el valor de .env.example
        ("pk-lf-1", "", False),
        ("pk-lf-1", "sk-lf-1", True),
    ],
)
def test_sin_llaves_no_hay_langfuse(publica: str | None, privada: str | None, activa: bool) -> None:
    assert (llaves_langfuse(_settings(publica, privada)) is not None) is activa
    if not activa:
        assert not construir_observador(_settings(publica, privada)).activo


def test_el_observador_inactivo_no_estorba() -> None:
    llm = LLMFalso([texto("R")])
    observador = Observador()
    grafo = construir_grafo(LLMObservado(llm, observador), [(BUSCAR, BuscarFalso())], "s")

    async def correr() -> Estado:
        with observador.pregunta("P") as raiz:
            final = cast("Estado", await grafo.ainvoke(estado_inicial("P")))  # pyright: ignore[reportUnknownMemberType]
            raiz.cerrar(respuesta_final(final))
        return final

    assert respuesta_final(asyncio.run(correr())) == "R"


# --- Trazas -------------------------------------------------------------------------


def _observador() -> tuple[Observador, InMemorySpanExporter]:
    # Llave distinta por test: Langfuse reutiliza el cliente de una misma llave pública.
    llave = f"pk-lf-{uuid.uuid4()}"
    exportador = InMemorySpanExporter()
    observador = construir_observador(_settings(llave, "sk-lf-x"), exportador)
    assert observador.activo
    return observador, exportador


def _atributo(span: ReadableSpan, nombre: str) -> object:
    return (span.attributes or {}).get(nombre)


def test_una_traza_por_pregunta_con_el_modelo_y_herramientas() -> None:
    observador, exportador = _observador()
    llm = LLMObservado(LLMFalso([pide("a"), texto("Dice LISR 93.", costo=0.002)]), observador)
    buscar = observar_herramienta("buscar", BuscarFalso(), observador)
    grafo = construir_grafo(llm, [(BUSCAR, buscar)], "sistema")
    pregunta = "Mi RFC es GODE561231GR8, ¿pago ISR?"

    async def correr() -> None:
        with observador.pregunta(
            pregunta, sesion="chat-1", usuario="jluis", etiquetas=["test"], modelo="gpt-6-luna"
        ) as raiz:
            final = cast("Estado", await grafo.ainvoke(estado_inicial(pregunta)))  # pyright: ignore[reportUnknownMemberType]
            raiz.cerrar(respuesta_final(final), llamadas=final["llamadas"])

    asyncio.run(correr())
    observador.vaciar()
    spans = exportador.get_finished_spans()
    por_nombre = {s.name: s for s in spans}
    # cada generation se llama como el modelo que respondió (LLMFalso dice "falso")
    assert sorted(s.name for s in spans) == ["buscar", "falso", "falso", "pregunta"]

    raiz = por_nombre["pregunta"]
    assert raiz.parent is None
    assert raiz.context is not None
    id_raiz = raiz.context.span_id
    assert all(s.parent and s.parent.span_id == id_raiz for s in spans if s != raiz)
    assert all(_atributo(s, "session.id") == "chat-1" for s in spans)
    assert all(_atributo(s, "user.id") == "jluis" for s in spans)
    # el modelo elegido marca toda la traza: etiqueta para filtrar y metadato
    assert all(
        "modelo:gpt-6-luna" in cast("tuple[str, ...]", _atributo(s, "langfuse.trace.tags"))
        for s in spans
    )
    assert json.loads(str(_atributo(raiz, "langfuse.trace.metadata.modelo"))) == "gpt-6-luna"
    # El RFC no sale del proceso: ni en la pregunta ni en lo que se le mandó a Claude.
    assert "GODE561231GR8" not in json.dumps([dict(s.attributes or {}) for s in spans])
    assert "[RFC]" in str(_atributo(raiz, "langfuse.observation.input"))
    assert _atributo(raiz, "langfuse.observation.output") == "Dice LISR 93."

    ultima = [s for s in spans if s.name == "falso"][-1]
    assert _atributo(ultima, "langfuse.observation.type") == "generation"
    costo = json.loads(str(_atributo(ultima, "langfuse.observation.cost_details")))
    assert costo == {"total": 0.002}
    uso = json.loads(str(_atributo(ultima, "langfuse.observation.usage_details")))
    assert uso["input"] == 10
    assert uso["output"] == 5


def test_una_herramienta_que_falla_queda_como_error() -> None:
    observador, exportador = _observador()

    async def falla(_argumentos: dict[str, object]) -> str:
        raise HerramientaError("Voyage no respondió")

    buscar = observar_herramienta("buscar", falla, observador)
    llm = LLMObservado(LLMFalso([pide("a"), texto("No pude buscar.")]), observador)
    grafo = construir_grafo(llm, [(BUSCAR, buscar)], "sistema")

    async def correr() -> Estado:
        with observador.pregunta("¿?"):
            return cast("Estado", await grafo.ainvoke(estado_inicial("¿?")))  # pyright: ignore[reportUnknownMemberType]

    final = asyncio.run(correr())
    observador.vaciar()
    (herramienta,) = [s for s in exportador.get_finished_spans() if s.name == "buscar"]
    assert _atributo(herramienta, "langfuse.observation.level") == "ERROR"
    # El grafo siguió: el error se le reporta a Claude, no rompe la pregunta.
    assert respuesta_final(final) == "No pude buscar."
    assert isinstance(final["mensajes"][-1], Mensaje)
    assert isinstance(final["mensajes"][-1].bloques[0], Texto)


def test_a_chatml_es_el_formato_de_chat_que_dibuja_langfuse() -> None:
    llamada = LlamadaHerramienta("t1", "buscar", {"consulta": "aguinaldo exento"})
    mensajes = [
        Mensaje.usuario("¿Cuánto del aguinaldo no paga?"),
        Mensaje(
            "asistente", (BloqueOpaco("anthropic", {"type": "thinking"}), Texto("Busco."), llamada)
        ),
        Mensaje.resultados([ResultadoHerramienta("t1", "[LISR 93] (ley) …")]),
        Mensaje("asistente", (Texto("30 días de salario mínimo."),)),
    ]
    assert a_chatml(mensajes, "sistema") == [
        {"role": "system", "content": "sistema"},
        {"role": "user", "content": "¿Cuánto del aguinaldo no paga?"},
        {
            "role": "assistant",
            "content": "Busco.",  # sin el razonamiento
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "buscar", "arguments": '{"consulta": "aguinaldo exento"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "[LISR 93] (ley) …"},
        {"role": "assistant", "content": "30 días de salario mínimo."},
    ]
    # El aviso de cierre trae resultados y texto en el mismo turno: van separados.
    cierre = Mensaje("usuario", (ResultadoHerramienta("t2", "no", True), Texto("Responde ya.")))
    assert a_chatml([cierre]) == [
        {"role": "tool", "tool_call_id": "t2", "content": "no"},
        {"role": "user", "content": "Responde ya."},
    ]
