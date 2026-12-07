"""Adaptador de Anthropic: traduce los tipos de `tipos.py` al SDK y de regreso.

Caché de prompt con dos puntos de corte (de los 4 que permite la API):

1. Explícito, al final del `system`. Herramientas y sistema son iguales en todas las
   preguntas, así que la pregunta 2 de una corrida lee de caché lo que escribió la 1.
2. Automático (`cache_control` en el nivel superior). La API lo pone en el último bloque y lo
   mueve conforme crece la conversación: cada vuelta del agente lee el prefijo anterior
   y solo escribe lo nuevo.

Con menos de 512 tokens en el prefijo la API no guarda nada y no avisa; `Uso` lo deja ver
(`cache_escritura` y `cache_lectura` en 0). Nada variable (fechas, ids) debe ir en el
sistema: cambiaría el prefijo y rompería la caché sin error.
"""

from collections.abc import AsyncIterator, Sequence
from typing import cast

import anthropic
from anthropic.types import (
    CacheControlEphemeralParam,
    Message,
    MessageParam,
    TextBlock,
    TextBlockParam,
    ToolChoiceNoneParam,
    ToolParam,
    ToolUseBlock,
)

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

PROVEEDOR = "anthropic"
CACHE: CacheControlEphemeralParam = {"type": "ephemeral"}
SIN_HERRAMIENTAS: ToolChoiceNoneParam = {"type": "none"}

MOTIVOS: dict[str, Motivo] = {
    "end_turn": "fin",
    "stop_sequence": "fin",
    "tool_use": "herramientas",
    "max_tokens": "tope_tokens",
    "model_context_window_exceeded": "tope_tokens",
    "refusal": "rechazo",
}

# Errores que fallarían igual en todas las llamadas: la corrida se detiene.
SIN_SALDO = (
    anthropic.PaymentRequiredError,
    anthropic.EnforcedSpendLimitReachedError,
    anthropic.ContractSpendLimitReachedError,
)


class ClaudeLLM:
    """`ClienteLLM` sobre la API de Anthropic.

    Recibe el cliente del SDK ya creado (ver `app.llm.crear_llm`): en los tests se le pasa
    uno con un transporte HTTP falso y nada sale a la red.
    """

    def __init__(
        self, cliente: anthropic.AsyncAnthropic, modelo: str, max_tokens: int = 8000
    ) -> None:
        precio_de(modelo)  # sin precio no se arranca: mejor fallar antes de gastar
        self._cliente = cliente
        self._modelo = modelo
        # Holgado: si el modelo razona antes de contestar, esos tokens también cuentan.
        self._max_tokens = max_tokens

    @property
    def modelo(self) -> str:
        return self._modelo

    async def chat(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        max_tokens: int | None = None,
        usar_herramientas: bool = True,
    ) -> Respuesta:
        try:
            r = await self._cliente.messages.create(
                model=self._modelo,
                max_tokens=max_tokens or self._max_tokens,
                system=_sistema(sistema),
                messages=_mensajes(mensajes),
                tools=_herramientas(herramientas),
                tool_choice=_eleccion(herramientas, usar_herramientas),
                cache_control=CACHE,
            )
        except anthropic.APIError as e:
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
        try:
            async with self._cliente.messages.stream(
                model=self._modelo,
                max_tokens=max_tokens or self._max_tokens,
                system=_sistema(sistema),
                messages=_mensajes(mensajes),
                tools=_herramientas(herramientas),
                tool_choice=_eleccion(herramientas, usar_herramientas),
                cache_control=CACHE,
            ) as stream:
                async for fragmento in stream.text_stream:
                    yield FragmentoTexto(fragmento)
                final = await stream.get_final_message()
        except anthropic.APIError as e:
            raise self._traducir(e) from e
        yield Fin(self._respuesta(final))

    def _respuesta(self, r: Message) -> Respuesta:
        uso = Uso(
            entrada=r.usage.input_tokens,
            cache_escritura=r.usage.cache_creation_input_tokens or 0,
            cache_lectura=r.usage.cache_read_input_tokens or 0,
            salida=r.usage.output_tokens,
        )
        return Respuesta(
            mensaje=Mensaje("asistente", tuple(_bloque(b) for b in r.content)),
            motivo=MOTIVOS.get(r.stop_reason or "", "otro"),
            uso=uso,
            costo_usd=costo_usd(self._modelo, uso),
            modelo=r.model,
        )

    def _traducir(self, e: anthropic.APIError) -> Exception:
        if isinstance(e, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
            return ConfiguracionLLMError(f"Claude rechazó la llave: {e}")
        if isinstance(e, anthropic.NotFoundError):
            return ConfiguracionLLMError(f"¿Existe el modelo {self._modelo!r}? {e}")
        if isinstance(e, SIN_SALDO):
            return ConfiguracionLLMError(f"Sin saldo o con el límite de gasto alcanzado: {e}")
        return ExternoLLMError(f"Claude: {e}")


# --- De nuestros tipos al SDK -------------------------------------------------------


def _sistema(sistema: str) -> list[TextBlockParam]:
    """El sistema como bloque, con el punto de caché explícito al final."""
    return [{"type": "text", "text": sistema, "cache_control": CACHE}]


def _herramientas(herramientas: Sequence[Herramienta]) -> list[ToolParam] | anthropic.Omit:
    if not herramientas:
        return anthropic.omit
    return [
        {
            "name": h.nombre,
            "description": h.descripcion,
            "input_schema": dict(h.esquema),
        }
        for h in herramientas
    ]


def _eleccion(
    herramientas: Sequence[Herramienta], usar: bool
) -> ToolChoiceNoneParam | anthropic.Omit:
    """Sin cambio salvo que se pidan herramientas descritas pero prohibidas."""
    return SIN_HERRAMIENTAS if herramientas and not usar else anthropic.omit


def _mensajes(mensajes: Sequence[Mensaje]) -> list[MessageParam]:
    # Los bloques se arman como dict simples; el cast le dice a Pyright que son MessageParam.
    convertidos = [
        {
            "role": "user" if m.rol == "usuario" else "assistant",
            "content": [p for b in m.bloques if (p := _bloque_param(b)) is not None],
        }
        for m in mensajes
    ]
    return cast("list[MessageParam]", convertidos)


def _bloque_param(b: Bloque) -> dict[str, object] | None:
    match b:
        case Texto(texto):
            return {"type": "text", "text": texto}
        case LlamadaHerramienta(id_, nombre, argumentos):
            return {"type": "tool_use", "id": id_, "name": nombre, "input": dict(argumentos)}
        case ResultadoHerramienta(id_, contenido, es_error):
            return {
                "type": "tool_result",
                "tool_use_id": id_,
                "content": contenido,
                "is_error": es_error,
            }
        case BloqueOpaco(proveedor, datos):
            # El razonamiento de otro proveedor no significa nada para Claude: se omite.
            return dict(datos) if proveedor == PROVEEDOR else None


# --- Del SDK a nuestros tipos -------------------------------------------------------


def _bloque(b: object) -> Bloque:
    if isinstance(b, TextBlock):
        return Texto(b.text)
    if isinstance(b, ToolUseBlock):
        return LlamadaHerramienta(b.id, b.name, b.input)
    # Razonamiento (thinking, redacted_thinking) y cualquier bloque nuevo del SDK: se
    # guarda tal cual para devolverlo en el siguiente turno.
    modelo = cast("anthropic.BaseModel", b)
    return BloqueOpaco(PROVEEDOR, modelo.model_dump(mode="json", exclude_none=True))
