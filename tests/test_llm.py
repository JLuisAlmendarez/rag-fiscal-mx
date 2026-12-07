"""La capa LLM con el SDK real de Anthropic y un servidor HTTP falso: nada sale a la red.

El cliente del SDK recibe un `MockTransport` de httpx2, la librería HTTP que usa el SDK:
así se prueba también el JSON que se manda y el que se lee, no solo nuestra lógica.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import anthropic
import httpx2 as httpx  # el HTTP que usa el SDK de Anthropic (dependencia suya)
import pytest
from pydantic import SecretStr
from pydantic_settings import SettingsConfigDict

from app.config import Settings
from app.llm import (
    BloqueOpaco,
    ClaudeLLM,
    ConfiguracionLLMError,
    Evento,
    ExternoLLMError,
    Fin,
    FragmentoTexto,
    Herramienta,
    Mensaje,
    Respuesta,
    ResultadoHerramienta,
    crear_llm,
)
from app.llm.precios import ModeloSinPrecioError

MODELO = "claude-haiku-5-5"
type JSON = dict[str, Any]


class Servidor:
    """Responde en orden las respuestas que se le dan y guarda cada petición recibida."""

    def __init__(self, *respuestas: httpx.Response) -> None:
        self._respuestas = list(respuestas)
        self.peticiones: list[JSON] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.peticiones.append(json.loads(request.content))
        return self._respuestas.pop(0)

    def llm(self) -> ClaudeLLM:
        http = httpx.AsyncClient(transport=httpx.MockTransport(self))
        cliente = anthropic.AsyncAnthropic(api_key="sk-prueba", max_retries=0, http_client=http)
        return ClaudeLLM(cliente, MODELO)


def mensaje(contenido: list[JSON], stop: str = "end_turn", **uso: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": MODELO,
            "content": contenido,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {
                "input_tokens": uso.get("entrada", 10),
                "output_tokens": uso.get("salida", 5),
                "cache_creation_input_tokens": uso.get("escritura", 0),
                "cache_read_input_tokens": uso.get("lectura", 0),
            },
        },
    )


def error(status: int, tipo: str) -> httpx.Response:
    return httpx.Response(status, json={"type": "error", "error": {"type": tipo, "message": "x"}})


def stream(*eventos: JSON) -> httpx.Response:
    cuerpo = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in eventos)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=cuerpo.encode()
    )


def chat(
    llm: ClaudeLLM, *mensajes: Mensaje, herramientas: list[Herramienta] | None = None
) -> Respuesta:
    return asyncio.run(
        llm.chat(
            sistema="Eres un asistente fiscal.", mensajes=mensajes, herramientas=herramientas or []
        )
    )


def recolectar(eventos: Callable[[], AsyncIterator[Evento]]) -> list[Evento]:
    async def todos() -> list[Evento]:
        return [e async for e in eventos()]

    return asyncio.run(todos())


PENSAMIENTO: JSON = {"type": "thinking", "thinking": "Debo citar LIVA 1.", "signature": "firma"}
BUSCAR = Herramienta(
    nombre="buscar",
    descripcion="Busca en la ley y el reglamento.",
    esquema={"type": "object", "properties": {"consulta": {"type": "string"}}},
)


# --- chat() -------------------------------------------------------------------------


def test_texto_sin_razonamiento_y_costo() -> None:
    servidor = Servidor(
        mensaje(
            [PENSAMIENTO, {"type": "text", "text": "La tasa es 16%."}], entrada=1000, salida=200
        )
    )
    r = chat(servidor.llm(), Mensaje.usuario("¿Tasa general del IVA?"))

    assert r.texto == "La tasa es 16%."  # el razonamiento no se cuela
    assert r.motivo == "fin"
    assert r.llamadas == ()
    assert isinstance(r.mensaje.bloques[0], BloqueOpaco)  # pero se conserva
    assert r.uso.entrada == 1000
    assert r.uso.salida == 200
    assert r.costo_usd == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1_000_000)


def test_la_peticion_lleva_los_dos_puntos_de_cache() -> None:
    servidor = Servidor(mensaje([{"type": "text", "text": "ok"}]))
    chat(servidor.llm(), Mensaje.usuario("hola"))
    p = servidor.peticiones[0]

    assert p["system"][-1]["cache_control"] == {"type": "ephemeral"}  # explícito, al final
    assert p["cache_control"] == {"type": "ephemeral"}  # automático, el historial
    assert p["model"] == MODELO
    assert "tools" not in p  # sin herramientas no se manda la lista vacía
    assert "temperature" not in p  # Haiku 5.5 rechaza temperature


def test_uso_de_cache_en_la_respuesta() -> None:
    servidor = Servidor(
        mensaje([{"type": "text", "text": "ok"}], entrada=50, escritura=2000, lectura=9000)
    )
    r = chat(servidor.llm(), Mensaje.usuario("hola"))

    assert (r.uso.cache_escritura, r.uso.cache_lectura) == (2000, 9000)
    assert r.costo_usd == pytest.approx((50 * 0.10 + 2000 * 0.125 + 9000 * 0.01 + 5 * 0.50) / 1e6)


def test_herramientas_de_ida_y_vuelta() -> None:
    servidor = Servidor(
        mensaje(
            [
                PENSAMIENTO,
                {"type": "tool_use", "id": "tu_1", "name": "buscar", "input": {"consulta": "IVA"}},
            ],
            stop="tool_use",
        ),
        mensaje([{"type": "text", "text": "Según LIVA 1, 16%."}]),
    )
    llm = servidor.llm()
    pregunta = Mensaje.usuario("¿Tasa del IVA?")

    primera = chat(llm, pregunta, herramientas=[BUSCAR])
    assert primera.motivo == "herramientas"
    [llamada] = primera.llamadas
    assert (llamada.id, llamada.nombre, dict(llamada.argumentos)) == (
        "tu_1",
        "buscar",
        {"consulta": "IVA"},
    )

    resultado = Mensaje.resultados([ResultadoHerramienta("tu_1", "LIVA 1: ... 16% ...")])
    segunda = chat(llm, pregunta, primera.mensaje, resultado, herramientas=[BUSCAR])
    assert segunda.texto == "Según LIVA 1, 16%."

    p = servidor.peticiones[1]
    assert p["tools"] == [
        {"name": "buscar", "description": BUSCAR.descripcion, "input_schema": dict(BUSCAR.esquema)}
    ]
    _, asistente, usuario = p["messages"]
    assert asistente["role"] == "assistant"
    assert asistente["content"][0] == PENSAMIENTO  # el razonamiento regresa intacto
    assert asistente["content"][1] == {
        "type": "tool_use",
        "id": "tu_1",
        "name": "buscar",
        "input": {"consulta": "IVA"},
    }
    assert usuario["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "tu_1",
            "content": "LIVA 1: ... 16% ...",
            "is_error": False,
        }
    ]


def test_herramientas_descritas_pero_prohibidas() -> None:
    servidor = Servidor(
        mensaje([{"type": "text", "text": "ok"}]), mensaje([{"type": "text", "text": "ok"}])
    )
    llm = servidor.llm()
    pregunta = [Mensaje.usuario("hola")]
    asyncio.run(llm.chat(sistema="s", mensajes=pregunta, herramientas=[BUSCAR]))
    asyncio.run(
        llm.chat(sistema="s", mensajes=pregunta, herramientas=[BUSCAR], usar_herramientas=False)
    )

    normal, cierre = servidor.peticiones
    assert "tool_choice" not in normal
    assert cierre["tool_choice"] == {"type": "none"}
    assert cierre["tools"][0]["name"] == "buscar"  # se siguen describiendo


def test_razonamiento_de_otro_proveedor_se_omite() -> None:
    servidor = Servidor(mensaje([{"type": "text", "text": "ok"}]))
    ajeno = Mensaje("asistente", (BloqueOpaco("openai", {"type": "reasoning"}),))
    chat(servidor.llm(), Mensaje.usuario("hola"), ajeno, Mensaje.usuario("¿sigues?"))

    assert servidor.peticiones[0]["messages"][1]["content"] == []


@pytest.mark.parametrize(
    ("respuesta", "esperado"),
    [
        (error(401, "authentication_error"), ConfiguracionLLMError),
        (error(404, "not_found_error"), ConfiguracionLLMError),
        (error(402, "billing_error"), ConfiguracionLLMError),
        (error(500, "api_error"), ExternoLLMError),
        (error(529, "overloaded_error"), ExternoLLMError),
    ],
)
def test_errores_traducidos(respuesta: httpx.Response, esperado: type[Exception]) -> None:
    with pytest.raises(esperado):
        chat(Servidor(respuesta).llm(), Mensaje.usuario("hola"))


def test_modelo_sin_precio_falla_antes_de_llamar() -> None:
    cliente = anthropic.AsyncAnthropic(api_key="sk-prueba")
    with pytest.raises(ModeloSinPrecioError):
        ClaudeLLM(cliente, "claude-desconocido")


# --- chat_stream() ------------------------------------------------------------------


def inicio() -> JSON:
    return {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": MODELO,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 1},
        },
    }


def final(stop: str, salida: int) -> list[JSON]:
    return [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": salida},
        },
        {"type": "message_stop"},
    ]


def test_stream_entrega_fragmentos_y_al_final_la_respuesta() -> None:
    servidor = Servidor(
        stream(
            inicio(),
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "La tasa "},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "es 16%."},
            },
            {"type": "content_block_stop", "index": 0},
            *final("end_turn", 8),
        )
    )
    llm = servidor.llm()
    eventos = recolectar(
        lambda: llm.chat_stream(sistema="Eres un asistente.", mensajes=[Mensaje.usuario("¿IVA?")])
    )

    assert eventos[:-1] == [FragmentoTexto("La tasa "), FragmentoTexto("es 16%.")]
    fin = eventos[-1]
    assert isinstance(fin, Fin)
    assert fin.respuesta.texto == "La tasa es 16%."
    assert fin.respuesta.uso.salida == 8
    assert servidor.peticiones[0]["stream"] is True
    assert servidor.peticiones[0]["cache_control"] == {"type": "ephemeral"}


def test_stream_con_llamada_a_herramienta() -> None:
    servidor = Servidor(
        stream(
            inicio(),
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "tu_1", "name": "buscar", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"consulta": '},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '"IVA"}'},
            },
            {"type": "content_block_stop", "index": 0},
            *final("tool_use", 20),
        )
    )
    llm = servidor.llm()
    eventos = recolectar(
        lambda: llm.chat_stream(
            sistema="Eres un asistente.", mensajes=[Mensaje.usuario("¿IVA?")], herramientas=[BUSCAR]
        )
    )

    [fin] = eventos  # sin texto: ningún fragmento, solo el Fin
    assert isinstance(fin, Fin)
    assert fin.respuesta.motivo == "herramientas"
    [llamada] = fin.respuesta.llamadas
    assert dict(llamada.argumentos) == {"consulta": "IVA"}


def test_stream_traduce_errores() -> None:
    llm = Servidor(error(401, "authentication_error")).llm()
    with pytest.raises(ConfiguracionLLMError):
        recolectar(lambda: llm.chat_stream(sistema="s", mensajes=[Mensaje.usuario("hola")]))


# --- crear_llm() --------------------------------------------------------------------


class SettingsSinArchivo(Settings):
    """Igual que Settings, pero sin leer `.env`: una llave local no cuenta."""

    model_config = SettingsConfigDict(env_file=None, extra="ignore")


def test_crear_llm_sin_llave_falla() -> None:
    with pytest.raises(ConfiguracionLLMError, match="ANTHROPIC_API_KEY"):
        crear_llm(SettingsSinArchivo(anthropic_api_key=None))


def test_crear_llm_usa_el_modelo_configurado() -> None:
    llm = crear_llm(
        SettingsSinArchivo(anthropic_api_key=SecretStr("sk-prueba"), anthropic_model=MODELO)
    )
    assert llm.modelo == MODELO
