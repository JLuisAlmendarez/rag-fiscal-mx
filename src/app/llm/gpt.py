"""Adaptador de OpenAI (modelos GPT) sobre la API de Responses.

Responses y no Chat Completions: en Chat Completions, `gpt-6-luna` solo usa herramientas
con el razonamiento apagado (`reasoning_effort="none"`); OpenAI recomienda Responses para
herramientas, y ahí funcionan con cualquier nivel de razonamiento.

- Sin estado en OpenAI (`store=False`): cada llamada manda la conversación completa, como
  con Claude. Para que el razonamiento de una vuelta llegue a la siguiente se pide cifrado
  (`include=["reasoning.encrypted_content"]`) y se guarda como `BloqueOpaco`.
- Caché de prompt automática (desde 1,024 tokens de prefijo); `prompt_cache_key` agrupa
  las llamadas del agente para que caigan en la misma caché. Se cobra igual que en Claude:
  lectura al 10% y escritura al 125% de la entrada.
- Los tokens de razonamiento cuentan como salida (se cobran a precio de salida).
"""

import json
from collections.abc import AsyncIterator, Sequence
from typing import Literal, TypedDict, cast

import openai
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseIncludable,
    ResponseInputItemParam,
    ResponseOutputMessage,
    ResponseOutputText,
    ToolParam,
)
from openai.types.shared_params import Reasoning

from app.llm.precios import costo_usd, precio_de
from app.llm.tipos import (
    Bloque,
    BloqueOpaco,
    ConfiguracionLLMError,
    Evento,
    ExternoLLMError,
    Fin,
    FragmentoTexto,
    Herramienta,
    LlamadaHerramienta,
    Mensaje,
    Motivo,
    Respuesta,
    ResultadoHerramienta,
    Texto,
    Uso,
)

PROVEEDOR = "openai"
type Esfuerzo = Literal["none", "low", "medium", "high"]


class _Parametros(TypedDict):
    """Lo que se manda a `responses.create()` y `responses.stream()`, con sus tipos."""

    model: str
    instructions: str
    input: list[ResponseInputItemParam]
    max_output_tokens: int
    reasoning: Reasoning
    store: bool
    include: list[ResponseIncludable]
    prompt_cache_key: str
    tools: list[ToolParam] | openai.Omit
    tool_choice: Literal["auto", "none"] | openai.Omit


class GPTLLM:
    """`ClienteLLM` sobre la API de Responses de OpenAI.

    Recibe el cliente del SDK ya creado (ver `app.llm.crear_llm`): en los tests se le pasa
    uno con un transporte HTTP falso y nada sale a la red.
    """

    def __init__(
        self,
        cliente: openai.AsyncOpenAI,
        modelo: str,
        max_tokens: int = 8000,
        esfuerzo: Esfuerzo = "low",
    ) -> None:
        precio_de(modelo)  # sin precio no se arranca: mejor fallar antes de gastar
        self._cliente = cliente
        self._modelo = modelo
        self._max_tokens = max_tokens
        self._esfuerzo: Esfuerzo = esfuerzo

    @property
    def modelo(self) -> str:
        return self._modelo

    def _parametros(
        self,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta],
        max_tokens: int | None,
        usar_herramientas: bool,
    ) -> _Parametros:
        return _Parametros(
            model=self._modelo,
            instructions=sistema,
            input=_entrada(mensajes),
            max_output_tokens=max_tokens or self._max_tokens,
            reasoning={"effort": self._esfuerzo},
            store=False,  # sin estado en OpenAI: la conversación viaja completa
            include=["reasoning.encrypted_content"],
            prompt_cache_key="rag-fiscal-mx",
            tools=_herramientas(herramientas) if herramientas else openai.omit,
            # "none": se describen las herramientas pero se prohíbe usarlas (para cerrar).
            tool_choice=("auto" if usar_herramientas else "none") if herramientas else openai.omit,
        )

    async def chat(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        max_tokens: int | None = None,
        usar_herramientas: bool = True,
    ) -> Respuesta:
        parametros = self._parametros(
            sistema, mensajes, herramientas, max_tokens, usar_herramientas
        )
        try:
            r = await self._cliente.responses.create(**parametros)
        except openai.APIError as e:
            raise self._traducir(e) from e
        return self._respuesta(r)

    async def chat_stream(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        max_tokens: int | None = None,
        usar_herramientas: bool = True,
    ) -> AsyncIterator[Evento]:
        parametros = self._parametros(
            sistema, mensajes, herramientas, max_tokens, usar_herramientas
        )
        try:
            async with self._cliente.responses.stream(**parametros) as stream:
                async for evento in stream:
                    if evento.type == "response.output_text.delta":
                        yield FragmentoTexto(evento.delta)
                final = await stream.get_final_response()
        except openai.APIError as e:
            raise self._traducir(e) from e
        yield Fin(self._respuesta(final))

    def _respuesta(self, r: Response) -> Respuesta:
        bloques = tuple(b for item in r.output for b in _bloques(item))
        return Respuesta(
            mensaje=Mensaje("asistente", bloques),
            motivo=_motivo(r, bloques),
            uso=(uso := _uso(r)),
            costo_usd=costo_usd(self._modelo, uso),
            modelo=r.model,
        )

    def _traducir(self, e: openai.APIError) -> Exception:
        if isinstance(e, openai.AuthenticationError | openai.PermissionDeniedError):
            return ConfiguracionLLMError(f"OpenAI rechazó la llave: {e}")
        if isinstance(e, openai.NotFoundError):
            return ConfiguracionLLMError(f"¿Existe el modelo {self._modelo!r}? {e}")
        if (
            isinstance(e, openai.RateLimitError)
            and getattr(e, "code", None) == "insufficient_quota"
        ):
            return ConfiguracionLLMError(f"OpenAI: sin saldo o con la cuota agotada: {e}")
        return ExternoLLMError(f"OpenAI: {e}")


# --- De nuestros tipos al SDK -------------------------------------------------------


def _herramientas(herramientas: Sequence[Herramienta]) -> list[ToolParam]:
    convertidas = [
        {
            "type": "function",
            "name": h.nombre,
            "description": h.descripcion,
            "parameters": dict(h.esquema),
            "strict": False,  # nuestros esquemas tienen campos opcionales
        }
        for h in herramientas
    ]
    return cast("list[ToolParam]", convertidas)


def _entrada(mensajes: Sequence[Mensaje]) -> list[ResponseInputItemParam]:
    """La conversación como lista de items, en el orden en que ocurrió.

    El orden importa: el razonamiento de una vuelta va antes de las llamadas que produjo,
    y cada `function_call_output` después de su `function_call`.
    """
    items: list[dict[str, object]] = []
    for m in mensajes:
        rol = "user" if m.rol == "usuario" else "assistant"
        for b in m.bloques:
            match b:
                case Texto(texto):
                    previo = items[-1] if items else None
                    if previo is not None and previo.get("role") == rol:
                        previo["content"] = f"{previo['content']}{texto}"  # texto contiguo
                    elif texto:
                        items.append({"role": rol, "content": texto})
                case LlamadaHerramienta(id_, nombre, argumentos):
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": id_,
                            "name": nombre,
                            "arguments": json.dumps(dict(argumentos), ensure_ascii=False),
                        }
                    )
                case ResultadoHerramienta(id_, contenido, es_error):
                    salida = f"Error: {contenido}" if es_error else contenido
                    items.append({"type": "function_call_output", "call_id": id_, "output": salida})
                case BloqueOpaco(proveedor, datos):
                    # El razonamiento cifrado de la vuelta anterior vuelve tal cual. El de
                    # otro proveedor (Claude) no significa nada para OpenAI: se omite.
                    if proveedor == PROVEEDOR:
                        items.append(dict(datos))
    return cast("list[ResponseInputItemParam]", items)


# --- Del SDK a nuestros tipos -------------------------------------------------------


def _bloques(item: object) -> list[Bloque]:
    if isinstance(item, ResponseOutputMessage):
        texto = "".join(c.text for c in item.content if isinstance(c, ResponseOutputText))
        return [Texto(texto)] if texto else []
    if isinstance(item, ResponseFunctionToolCall):
        try:
            argumentos = json.loads(item.arguments or "{}")
        except json.JSONDecodeError:
            argumentos = {"_crudo": item.arguments}
        return [LlamadaHerramienta(item.call_id, item.name, argumentos)]
    # Razonamiento (con su contenido cifrado) y cualquier item nuevo: se guarda tal cual
    # para devolverlo en la siguiente vuelta.
    modelo = cast("openai.BaseModel", item)
    return [BloqueOpaco(PROVEEDOR, modelo.model_dump(mode="json", exclude_none=True))]


def _motivo(r: Response, bloques: Sequence[Bloque]) -> Motivo:
    if r.status == "incomplete":
        razon = r.incomplete_details.reason if r.incomplete_details else None
        if razon == "content_filter":
            return "rechazo"
        return "tope_tokens" if razon == "max_output_tokens" else "otro"
    if any(isinstance(b, LlamadaHerramienta) for b in bloques):
        return "herramientas"
    return "fin" if r.status == "completed" else "otro"


def _uso(r: Response) -> Uso:
    """`input_tokens` incluye lo leído y escrito en caché; aquí se separan como en Claude."""
    if r.usage is None:
        return Uso()
    detalles = r.usage.input_tokens_details
    lectura = detalles.cached_tokens or 0
    escritura = detalles.cache_write_tokens or 0
    return Uso(
        entrada=max(r.usage.input_tokens - lectura - escritura, 0),
        cache_escritura=escritura,
        cache_lectura=lectura,
        salida=r.usage.output_tokens,
    )
