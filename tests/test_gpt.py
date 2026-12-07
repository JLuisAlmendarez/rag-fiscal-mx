"""El adaptador de OpenAI con el SDK real y un servidor HTTP falso: nada sale a la red.

Igual que `test_llm.py`: el cliente del SDK recibe un `MockTransport` de httpx2, así que se
prueba el JSON que va a la API de Responses y el que se lee de vuelta.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2 as httpx  # el HTTP que usa el SDK de OpenAI (dependencia suya)
import openai
import pytest
from pydantic import SecretStr
from pydantic_settings import SettingsConfigDict

from app.config import Settings
from app.llm import (
    GPTLLM,
    MODELOS,
    BloqueOpaco,
    ClaudeLLM,
    ConfiguracionLLMError,
    Evento,
    ExternoLLMError,
    Fin,
    FragmentoTexto,
    Herramienta,
    LlamadaHerramienta,
    Mensaje,
    ModeloDesconocidoError,
    Respuesta,
    ResultadoHerramienta,
    Texto,
    crear_llm,
    modelo_de,
    modelos_de_chat,
)
from app.llm.precios import PRECIOS, costo_usd
from app.llm.tipos import Uso

MODELO = "gpt-6-luna"
type JSON = dict[str, Any]

BUSCAR = Herramienta(
    "buscar", "Busca en las leyes.", {"type": "object", "properties": {"q": {"type": "string"}}}
)


class Servidor:
    """Responde en orden las respuestas que se le dan y guarda cada petición recibida."""

    def __init__(self, *respuestas: httpx.Response) -> None:
        self._respuestas = list(respuestas)
        self.peticiones: list[JSON] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.peticiones.append(json.loads(request.content))
        return self._respuestas.pop(0)

    def llm(self) -> GPTLLM:
        http = httpx.AsyncClient(transport=httpx.MockTransport(self))
        cliente = openai.AsyncOpenAI(api_key="sk-prueba", max_retries=0, http_client=http)
        return GPTLLM(cliente, MODELO)


def mensaje(texto: str, id_: str = "msg_1") -> JSON:
    return {
        "type": "message",
        "id": id_,
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": texto, "annotations": []}],
    }


def llamada(call_id: str, argumentos: str) -> JSON:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": "buscar",
        "arguments": argumentos,
        "status": "completed",
    }


RAZONAMIENTO: JSON = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "encrypted_content": "cifrado==",
}


def cuerpo(
    items: list[JSON],
    status: str = "completed",
    razon: str | None = None,
    **uso: int,
) -> JSON:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": MODELO,
        "status": status,
        "incomplete_details": {"reason": razon} if razon else None,
        "output": items,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": uso.get("entrada", 100),
            "input_tokens_details": {
                "cached_tokens": uso.get("lectura", 0),
                "cache_write_tokens": uso.get("escritura", 0),
            },
            "output_tokens": uso.get("salida", 20),
            "output_tokens_details": {"reasoning_tokens": uso.get("razonamiento", 0)},
            "total_tokens": uso.get("entrada", 100) + uso.get("salida", 20),
        },
    }


def respuesta(items: list[JSON], **kw: Any) -> httpx.Response:
    return httpx.Response(200, json=cuerpo(items, **kw))


def error(status: int, code: str | None = None) -> httpx.Response:
    return httpx.Response(
        status, json={"error": {"message": "x", "type": "error", "code": code, "param": None}}
    )


def chat(llm: GPTLLM, *mensajes: Mensaje, usar: bool = True) -> Respuesta:
    return asyncio.run(
        llm.chat(
            sistema="Eres fiscal.", mensajes=mensajes, herramientas=[BUSCAR], usar_herramientas=usar
        )
    )


def recolectar(eventos: Callable[[], AsyncIterator[Evento]]) -> list[Evento]:
    async def todos() -> list[Evento]:
        return [e async for e in eventos()]

    return asyncio.run(todos())


# --- chat() -------------------------------------------------------------------------


def test_texto_uso_y_costo() -> None:
    servidor = Servidor(
        respuesta(
            [RAZONAMIENTO, mensaje("Es 16%.")], entrada=1000, lectura=600, escritura=100, salida=50
        )
    )
    r = chat(servidor.llm(), Mensaje.usuario("¿Tasa del IVA?"))

    assert r.texto == "Es 16%."
    assert r.motivo == "fin"
    assert r.modelo == MODELO
    # input_tokens incluye lo leído y escrito en caché: se separa como en Claude.
    assert r.uso == Uso(entrada=300, cache_escritura=100, cache_lectura=600, salida=50)
    assert r.costo_usd == pytest.approx(costo_usd(MODELO, r.uso))
    # el razonamiento se guarda, cifrado, para devolverlo
    assert isinstance(r.mensaje.bloques[0], BloqueOpaco)
    assert r.mensaje.bloques[0].datos["encrypted_content"] == "cifrado=="


def test_la_peticion() -> None:
    servidor = Servidor(respuesta([mensaje("hola")]))
    chat(servidor.llm(), Mensaje.usuario("hola"))
    p = servidor.peticiones[0]

    assert p["model"] == MODELO
    assert p["instructions"] == "Eres fiscal."
    assert p["input"] == [{"role": "user", "content": "hola"}]
    assert p["store"] is False  # sin estado en OpenAI
    assert p["include"] == ["reasoning.encrypted_content"]
    assert p["reasoning"] == {"effort": "low"}
    assert p["tool_choice"] == "auto"
    assert p["tools"] == [
        {
            "type": "function",
            "name": "buscar",
            "description": "Busca en las leyes.",
            "parameters": BUSCAR.esquema,
            "strict": False,
        }
    ]


def test_sin_usar_herramientas_las_describe_pero_las_prohibe() -> None:
    servidor = Servidor(respuesta([mensaje("cierro")]))
    chat(servidor.llm(), Mensaje.usuario("hola"), usar=False)
    assert servidor.peticiones[0]["tool_choice"] == "none"


def test_herramientas_de_ida_y_vuelta() -> None:
    servidor = Servidor(
        respuesta([RAZONAMIENTO, llamada("c1", '{"q": "IVA"}')]),
        respuesta([mensaje("Es 16% (LIVA 1).")]),
    )
    llm = servidor.llm()
    pregunta = Mensaje.usuario("¿Tasa del IVA?")

    r1 = chat(llm, pregunta)
    assert r1.motivo == "herramientas"
    assert r1.llamadas == (LlamadaHerramienta("c1", "buscar", {"q": "IVA"}),)

    resultados = Mensaje.resultados([ResultadoHerramienta("c1", "LIVA 1: 16%")])
    r2 = chat(llm, pregunta, r1.mensaje, resultados)
    assert r2.texto == "Es 16% (LIVA 1)."

    entrada = servidor.peticiones[1]["input"]
    assert [i.get("type", i.get("role")) for i in entrada] == [
        "user",
        "reasoning",  # antes de la llamada que produjo
        "function_call",
        "function_call_output",
    ]
    assert entrada[1]["encrypted_content"] == "cifrado=="
    assert entrada[2] == {
        "type": "function_call",
        "call_id": "c1",
        "name": "buscar",
        "arguments": '{"q": "IVA"}',
    }
    assert entrada[3] == {"type": "function_call_output", "call_id": "c1", "output": "LIVA 1: 16%"}


def test_un_error_de_herramienta_se_marca_en_la_salida() -> None:
    servidor = Servidor(respuesta([mensaje("ok")]))
    resultados = Mensaje.resultados([ResultadoHerramienta("c1", "no existe", es_error=True)])
    chat(servidor.llm(), Mensaje.usuario("x"), resultados)
    assert servidor.peticiones[0]["input"][1]["output"] == "Error: no existe"


def test_el_razonamiento_de_claude_se_omite_y_el_texto_del_asistente_viaja() -> None:
    servidor = Servidor(respuesta([mensaje("ok")]))
    previo = Mensaje("asistente", (BloqueOpaco("anthropic", {"type": "thinking"}), Texto("Hola.")))
    chat(servidor.llm(), Mensaje.usuario("a"), previo, Mensaje.usuario("b"))
    assert servidor.peticiones[0]["input"] == [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "Hola."},
        {"role": "user", "content": "b"},
    ]


def test_argumentos_que_no_son_json_no_rompen() -> None:
    servidor = Servidor(respuesta([llamada("c1", "{roto")]))
    r = chat(servidor.llm(), Mensaje.usuario("x"))
    assert r.llamadas[0].argumentos == {"_crudo": "{roto"}


@pytest.mark.parametrize(
    ("razon", "motivo"),
    [("max_output_tokens", "tope_tokens"), ("content_filter", "rechazo"), ("max_messages", "otro")],
)
def test_motivos_de_respuesta_incompleta(razon: str, motivo: str) -> None:
    servidor = Servidor(respuesta([mensaje("a medias")], status="incomplete", razon=razon))
    assert chat(servidor.llm(), Mensaje.usuario("x")).motivo == motivo


@pytest.mark.parametrize(
    ("status", "code", "tipo"),
    [
        (401, None, ConfiguracionLLMError),
        (403, None, ConfiguracionLLMError),
        (404, None, ConfiguracionLLMError),
        (429, "insufficient_quota", ConfiguracionLLMError),
        (429, "rate_limit_exceeded", ExternoLLMError),
        (500, None, ExternoLLMError),
    ],
)
def test_errores(status: int, code: str | None, tipo: type[Exception]) -> None:
    servidor = Servidor(error(status, code))
    with pytest.raises(tipo):
        chat(servidor.llm(), Mensaje.usuario("x"))


# --- chat_stream() ------------------------------------------------------------------


def sse(*eventos: JSON) -> httpx.Response:
    numerados = [{**e, "sequence_number": i} for i, e in enumerate(eventos)]
    texto = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in numerados)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=texto.encode()
    )


def test_stream_da_fragmentos_y_al_final_la_respuesta() -> None:
    vacio: JSON = {**mensaje(""), "content": [], "status": "in_progress"}
    parte: JSON = {"type": "output_text", "text": "", "annotations": []}
    delta: JSON = {"item_id": "msg_1", "output_index": 0, "content_index": 0, "logprobs": []}
    servidor = Servidor(
        sse(
            {"type": "response.created", "response": cuerpo([], status="in_progress")},
            {"type": "response.output_item.added", "output_index": 0, "item": vacio},
            {
                "type": "response.content_part.added",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "part": parte,
            },
            {"type": "response.output_text.delta", "delta": "Es ", **delta},
            {"type": "response.output_text.delta", "delta": "16%.", **delta},
            {"type": "response.completed", "response": cuerpo([mensaje("Es 16%.")], salida=7)},
        )
    )
    llm = servidor.llm()
    eventos = recolectar(lambda: llm.chat_stream(sistema="s", mensajes=[Mensaje.usuario("x")]))

    assert eventos[:2] == [FragmentoTexto("Es "), FragmentoTexto("16%.")]
    fin = eventos[-1]
    assert isinstance(fin, Fin)
    assert fin.respuesta.texto == "Es 16%."
    assert fin.respuesta.uso.salida == 7
    assert servidor.peticiones[0]["stream"] is True


def test_stream_traduce_errores() -> None:
    llm = Servidor(error(401)).llm()
    with pytest.raises(ConfiguracionLLMError):
        recolectar(lambda: llm.chat_stream(sistema="s", mensajes=[Mensaje.usuario("x")]))


# --- Catálogo y crear_llm() ---------------------------------------------------------


class SettingsSinArchivo(Settings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")


def test_todo_modelo_del_catalogo_tiene_precio() -> None:
    assert all(m.id in PRECIOS for m in MODELOS)


def test_el_chat_ofrece_haiku_y_luna_pero_no_sonnet() -> None:
    assert [m.id for m in modelos_de_chat()] == ["claude-haiku-5-5", "gpt-6-luna"]


def test_modelo_desconocido() -> None:
    with pytest.raises(ModeloDesconocidoError):
        modelo_de("gpt-4o")


def test_luna_cobra_la_tarifa_larga_arriba_de_272k() -> None:
    corto = costo_usd(MODELO, Uso(entrada=272_000, salida=1000))
    largo = costo_usd(MODELO, Uso(entrada=272_001, salida=1000))
    assert corto == pytest.approx((272_000 * 0.10 + 1000 * 0.50) / 1e6)
    assert largo == pytest.approx((272_001 * 0.20 + 1000 * 0.75) / 1e6)


def test_crear_llm_elige_el_proveedor_por_el_modelo() -> None:
    settings = SettingsSinArchivo(
        anthropic_api_key=SecretStr("sk-a"), openai_api_key=SecretStr("sk-o")
    )
    assert isinstance(crear_llm(settings), ClaudeLLM)
    luna = crear_llm(settings, "gpt-6-luna")
    assert isinstance(luna, GPTLLM)
    assert luna.modelo == MODELO


def test_crear_llm_sin_llave_de_openai_falla() -> None:
    settings = SettingsSinArchivo(anthropic_api_key=SecretStr("sk-a"), openai_api_key=None)
    with pytest.raises(ConfiguracionLLMError, match="OPENAI_API_KEY"):
        crear_llm(settings, "gpt-6-luna")
