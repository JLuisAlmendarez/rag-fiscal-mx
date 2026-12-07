"""Trazas en Langfuse: una por pregunta, con cada llamada al modelo y cada herramienta.

    pregunta (agent) ── gpt-6-luna (generation): tokens, caché, costo en USD
                     ├─ buscar (tool): consulta → artículos
                     ├─ gpt-6-luna (generation)
                     └─ …

La traza la abre quien recibe la pregunta (Chainlit, la API, la terminal, las evals) con
`Observador.pregunta`, que la marca con el modelo elegido (etiqueta `modelo:<id>` y
metadato `modelo`): en Langfuse se filtran y comparan las trazas por modelo. Las llamadas
al modelo y a las herramientas se registran solas porque
`crear_agente` envuelve el LLM (`LLMObservado`) y cada herramienta (`observar_herramienta`).
El grafo no sabe nada de Langfuse.

Sin llaves de Langfuse en `.env`, `Observador` no hace nada: la terminal, las evals y los
tests corren igual. Antes de salir de Langfuse, el texto pasa por `enmascarar`: las
preguntas reales pueden traer RFC, CURP, correos, teléfonos, CLABE o tarjetas.
"""

import json
import re
from collections.abc import AsyncIterator, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

from langfuse import Langfuse, is_langfuse_span, propagate_attributes
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter

from app.config import Settings
from app.llm import (
    ClienteLLM,
    Evento,
    Fin,
    Herramienta,
    LlamadaHerramienta,
    Mensaje,
    Respuesta,
    ResultadoHerramienta,
    Texto,
)
from app.tools.base import Ejecutor, HerramientaError

# --- Enmascarado de datos personales --------------------------------------------------

# El orden importa: la CURP (18) va antes que el RFC (12 o 13), con el que comparte inicio,
# y la CLABE (18 dígitos) antes que la tarjeta (16).
PATRONES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Z][AEIOUX][A-Z]{2}\d{6}[HM][A-Z]{5}[A-Z0-9]\d\b", re.I), "[CURP]"),
    (re.compile(r"\b[A-ZÑ&]{3,4}\d{6}[A-Z0-9]{3}\b", re.I), "[RFC]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), "[CORREO]"),
    (re.compile(r"(?<![\d.,])\d{18}(?![\d.,])"), "[CLABE]"),
    (re.compile(r"(?<![\d.,])(?:\d{4}[ -]?){3}\d{4}(?![\d.,])"), "[TARJETA]"),
    (
        re.compile(r"(?<![\d.,])(?:\+?52[ -]?)?\d{2,3}[ -]?\d{3,4}[ -]?\d{4}(?![\d.,])"),
        "[TELÉFONO]",
    ),
)


def enmascarar_texto(texto: str) -> str:
    for patron, reemplazo in PATRONES:
        texto = patron.sub(reemplazo, texto)
    return texto


def enmascarar(*, data: Any, **_: Any) -> Any:
    """La función `mask` de Langfuse: recorre lo que se va a enviar y tapa los datos."""
    if isinstance(data, str):
        return enmascarar_texto(data)
    if isinstance(data, dict):
        return {k: enmascarar(data=v) for k, v in cast("dict[Any, Any]", data).items()}
    if isinstance(data, list | tuple):
        return [enmascarar(data=v) for v in cast("Sequence[Any]", data)]
    return data


# --- Lo que se registra de cada cosa -------------------------------------------------


def a_chatml(mensajes: Sequence[Mensaje], sistema: str | None = None) -> list[dict[str, Any]]:
    """Los mensajes en el formato de chat que Langfuse sabe dibujar (el de OpenAI).

    `system`, `user`, `assistant` (con `tool_calls` si pidió herramientas) y un mensaje
    `tool` por cada resultado. El razonamiento (`BloqueOpaco`) no se envía: es del
    proveedor y no aporta a la traza.
    """
    salida: list[dict[str, Any]] = []
    if sistema is not None:
        salida.append({"role": "system", "content": sistema})
    for m in mensajes:
        texto = "".join(b.texto for b in m.bloques if isinstance(b, Texto))
        if m.rol == "asistente":
            llamadas = [b for b in m.bloques if isinstance(b, LlamadaHerramienta)]
            mensaje: dict[str, Any] = {"role": "assistant", "content": texto}
            if llamadas:
                mensaje["tool_calls"] = [
                    {
                        "id": ll.id,
                        "type": "function",
                        "function": {
                            "name": ll.nombre,
                            "arguments": json.dumps(dict(ll.argumentos), ensure_ascii=False),
                        },
                    }
                    for ll in llamadas
                ]
            salida.append(mensaje)
            continue
        for b in m.bloques:
            if isinstance(b, ResultadoHerramienta):
                salida.append({"role": "tool", "tool_call_id": b.id, "content": b.contenido})
        if texto:
            salida.append({"role": "user", "content": texto})
    return salida


def uso_y_costo(r: Respuesta) -> tuple[dict[str, int], dict[str, float]]:
    """Tokens por tipo y costo calculado por `llm/precios.py`: Langfuse no adivina precios."""
    u = r.uso
    uso = {
        "input": u.entrada,
        "cache_creation_input_tokens": u.cache_escritura,
        "cache_read_input_tokens": u.cache_lectura,
        "output": u.salida,
    }
    return uso, {"total": r.costo_usd}


@dataclass
class Raiz:
    """La observación de una pregunta: al terminar se le agrega la respuesta."""

    _obs: Any = None
    traza: str | None = None  # id de la traza en Langfuse, para colgarle scores

    def cerrar(self, respuesta: str, **metadatos: object) -> None:
        if self._obs is not None:
            self._obs.update(output=respuesta, metadata=metadatos)


class Observador:
    """Abre las trazas en Langfuse, o no hace nada si no hay cliente."""

    def __init__(self, cliente: Langfuse | None = None) -> None:
        self.cliente = cliente

    @property
    def activo(self) -> bool:
        return self.cliente is not None

    @contextmanager
    def pregunta(
        self,
        pregunta: str,
        *,
        sesion: str | None = None,
        usuario: str | None = None,
        etiquetas: Sequence[str] = (),
        modelo: str | None = None,
    ) -> Generator[Raiz]:
        """La traza de una pregunta. `sesion` agrupa las preguntas de un mismo chat,
        `usuario` las sesiones de una misma persona (menú *Users* de Langfuse) y `modelo`
        es el id del catálogo con que se responde."""
        if self.cliente is None:
            yield Raiz()
            return
        tags = [*etiquetas, f"modelo:{modelo}"] if modelo else list(etiquetas)
        # propagate_attributes primero: todo lo que se abra dentro hereda sesión y etiquetas.
        with (
            propagate_attributes(
                session_id=sesion,
                user_id=usuario,
                tags=tags,
                trace_name="pregunta",
                metadata={"modelo": modelo} if modelo else None,
            ),
            self.cliente.start_as_current_observation(
                name="pregunta", as_type="agent", input=pregunta
            ) as obs,
        ):
            yield Raiz(obs, self.cliente.get_current_trace_id())

    @contextmanager
    def generacion(self, modelo: str, sistema: str, mensajes: Sequence[Mensaje]) -> Generator[Any]:
        if self.cliente is None:
            yield None
            return
        with self.cliente.start_as_current_observation(
            name=modelo, as_type="generation", model=modelo, input=a_chatml(mensajes, sistema)
        ) as obs:
            yield obs

    @contextmanager
    def herramienta(self, nombre: str, argumentos: dict[str, object]) -> Generator[Any]:
        if self.cliente is None:
            yield None
            return
        with self.cliente.start_as_current_observation(
            name=nombre, as_type="tool", input=argumentos
        ) as obs:
            yield obs

    def puntuar(self, traza: str | None, nombre: str, valor: float, comentario: str = "") -> None:
        """Un score numérico en la traza de una pregunta (DeepEval los manda aquí)."""
        if self.cliente is not None and traza is not None:
            self.cliente.create_score(
                trace_id=traza, name=nombre, value=valor, comment=comentario or None
            )

    def vaciar(self) -> None:
        """Envía lo pendiente. Hace falta antes de salir en la terminal y en las evals."""
        if self.cliente is not None:
            self.cliente.flush()


# --- Envolturas: el LLM y las herramientas, observados ------------------------------


class LLMObservado:
    """Un `ClienteLLM` que registra cada llamada como generation dentro de la traza actual."""

    def __init__(self, llm: ClienteLLM, observador: Observador) -> None:
        self._llm = llm
        self._observador = observador

    @property
    def modelo(self) -> str:
        return self._llm.modelo

    async def chat(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        max_tokens: int | None = None,
        usar_herramientas: bool = True,
    ) -> Respuesta:
        with self._observador.generacion(self.modelo, sistema, mensajes) as obs:
            r = await self._llm.chat(
                sistema=sistema,
                mensajes=mensajes,
                herramientas=herramientas,
                max_tokens=max_tokens,
                usar_herramientas=usar_herramientas,
            )
            _registrar(obs, r)
            return r

    async def chat_stream(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        max_tokens: int | None = None,
        usar_herramientas: bool = True,
    ) -> AsyncIterator[Evento]:
        with self._observador.generacion(self.modelo, sistema, mensajes) as obs:
            flujo = self._llm.chat_stream(
                sistema=sistema,
                mensajes=mensajes,
                herramientas=herramientas,
                max_tokens=max_tokens,
                usar_herramientas=usar_herramientas,
            )
            async for evento in flujo:
                if isinstance(evento, Fin):
                    _registrar(obs, evento.respuesta)
                yield evento


def _registrar(obs: Any, r: Respuesta) -> None:
    if obs is None:
        return
    uso, costo = uso_y_costo(r)
    salida = a_chatml([r.mensaje])[0]
    obs.update(output=salida, usage_details=uso, cost_details=costo, metadata={"motivo": r.motivo})


def observar_herramienta(nombre: str, ejecutor: Ejecutor, observador: Observador) -> Ejecutor:
    """El mismo ejecutor, con un span `tool` por llamada (marcado como error si falla)."""

    async def observado(argumentos: dict[str, object]) -> str:
        with observador.herramienta(nombre, argumentos) as obs:
            try:
                salida = await ejecutor(argumentos)
            except HerramientaError as e:
                if obs is not None:
                    obs.update(output=str(e), level="ERROR", status_message=str(e))
                raise
            if obs is not None:
                obs.update(output=salida)
            return salida

    return observado


# --- Creación ----------------------------------------------------------------------


def llaves_langfuse(settings: Settings) -> tuple[str, str] | None:
    """Las llaves del proyecto, o None si faltan o siguen con el valor de .env.example."""
    publica = (settings.langfuse_public_key or "").strip()
    secreto = settings.langfuse_secret_key
    privada = secreto.get_secret_value().strip() if secreto else ""
    if not publica or not privada or "GENERAR" in publica or "GENERAR" in privada:
        return None
    return publica, privada


def construir_observador(settings: Settings, exportador: SpanExporter | None = None) -> Observador:
    """Un observador nuevo. `exportador` reemplaza el envío a Langfuse (los tests lo usan)."""
    llaves = llaves_langfuse(settings)
    if llaves is None:
        return Observador()
    cliente = Langfuse(
        public_key=llaves[0],
        secret_key=llaves[1],
        host=settings.langfuse_host,
        mask=enmascarar,
        # Un proveedor propio y solo nuestros spans: Chainlit trae su propia instrumentación
        # de OpenTelemetry y no queremos sus spans (ni duplicados) en Langfuse.
        tracer_provider=TracerProvider(),
        should_export_span=is_langfuse_span,
        span_exporter=exportador,
    )
    return Observador(cliente)


_observador: Observador | None = None


def crear_observador(settings: Settings) -> Observador:
    """El observador del proceso: Langfuse está pensado para un cliente por proceso."""
    global _observador  # noqa: PLW0603 - se crea una sola vez, al primer uso
    if _observador is None:
        _observador = construir_observador(settings)
    return _observador
