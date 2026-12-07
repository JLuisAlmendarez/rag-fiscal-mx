"""Tipos de la capa LLM, independientes del proveedor.

El grafo, Chainlit y las evals hablan con Claude solo a través de estos tipos. Cada
adaptador (hoy `claude.py`; después uno de OpenAI) traduce de y hacia su SDK.
"""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

type Rol = Literal["usuario", "asistente"]

# Por qué terminó el turno del modelo:
# fin           contestó y no pide nada más
# herramientas  pide llamar una o más herramientas
# tope_tokens   se cortó por max_tokens o por el tamaño del contexto
# rechazo       el modelo se negó a responder
# otro          cualquier otro motivo del proveedor
type Motivo = Literal["fin", "herramientas", "tope_tokens", "rechazo", "otro"]


# --- Bloques de un mensaje ----------------------------------------------------------


@dataclass(frozen=True)
class Texto:
    texto: str


@dataclass(frozen=True)
class LlamadaHerramienta:
    """El modelo pide ejecutar una herramienta con estos argumentos."""

    id: str
    nombre: str
    argumentos: Mapping[str, object]


@dataclass(frozen=True)
class ResultadoHerramienta:
    """Lo que regresó la herramienta; `id` es el de la `LlamadaHerramienta` que responde."""

    id: str
    contenido: str
    es_error: bool = False


@dataclass(frozen=True)
class BloqueOpaco:
    """Un bloque que solo entiende su proveedor, como el razonamiento de Claude.

    No se muestra al usuario, pero se conserva en el historial y se devuelve tal cual: la
    API de Anthropic exige recibir de vuelta el razonamiento de un turno que usó herramientas.
    """

    proveedor: str
    datos: Mapping[str, object]


type Bloque = Texto | LlamadaHerramienta | ResultadoHerramienta | BloqueOpaco


@dataclass(frozen=True)
class Mensaje:
    rol: Rol
    bloques: tuple[Bloque, ...]

    @classmethod
    def usuario(cls, texto: str) -> "Mensaje":
        return cls("usuario", (Texto(texto),))

    @classmethod
    def resultados(cls, resultados: Sequence[ResultadoHerramienta]) -> "Mensaje":
        """El turno que devuelve al modelo los resultados de sus herramientas."""
        return cls("usuario", tuple(resultados))


@dataclass(frozen=True)
class Herramienta:
    """Una herramienta que el modelo puede pedir: nombre, para qué sirve y su JSON Schema."""

    nombre: str
    descripcion: str
    esquema: Mapping[str, object]


# --- Lo que regresa una llamada -----------------------------------------------------


@dataclass(frozen=True)
class Uso:
    """Tokens de una llamada, separados porque cada tipo tiene otro precio.

    entrada          entrada normal, después del último punto de caché
    cache_escritura  entrada que se escribió en la caché (1.25x)
    cache_lectura    entrada que se leyó de la caché (0.1x)
    salida           lo que escribió el modelo, razonamiento incluido
    """

    entrada: int = 0
    cache_escritura: int = 0
    cache_lectura: int = 0
    salida: int = 0

    @property
    def prompt(self) -> int:
        """Tamaño total del prompt: lo que cuenta para el umbral de precio de Haiku."""
        return self.entrada + self.cache_escritura + self.cache_lectura

    def __add__(self, otro: "Uso") -> "Uso":
        return Uso(
            self.entrada + otro.entrada,
            self.cache_escritura + otro.cache_escritura,
            self.cache_lectura + otro.cache_lectura,
            self.salida + otro.salida,
        )


@dataclass(frozen=True)
class Respuesta:
    mensaje: Mensaje  # el turno del asistente completo, para agregarlo al historial
    motivo: Motivo
    uso: Uso
    costo_usd: float
    modelo: str

    @property
    def texto(self) -> str:
        """Solo el texto para el usuario: sin razonamiento ni llamadas a herramientas."""
        return "".join(b.texto for b in self.mensaje.bloques if isinstance(b, Texto))

    @property
    def llamadas(self) -> tuple[LlamadaHerramienta, ...]:
        return tuple(b for b in self.mensaje.bloques if isinstance(b, LlamadaHerramienta))


# --- Streaming ----------------------------------------------------------------------


@dataclass(frozen=True)
class FragmentoTexto:
    """Un pedazo de texto conforme llega."""

    texto: str


@dataclass(frozen=True)
class Fin:
    """Último evento del stream: la respuesta completa, igual a la que daría `chat()`."""

    respuesta: Respuesta


type Evento = FragmentoTexto | Fin


# --- Errores ------------------------------------------------------------------------


class LLMError(Exception):
    """Base de los errores de la capa LLM."""


class ConfiguracionLLMError(LLMError):
    """Llave inválida, modelo inexistente, sin saldo o sin precio: fallaría todo, se detiene."""


class ExternoLLMError(LLMError):
    """Falla de la API (caída, saturación, timeout) después de los reintentos del SDK."""


# --- La interfaz --------------------------------------------------------------------


class ClienteLLM(Protocol):
    """Lo que el resto del sistema necesita de un modelo de lenguaje."""

    @property
    def modelo(self) -> str: ...

    async def chat(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        max_tokens: int | None = None,
        usar_herramientas: bool = True,
    ) -> Respuesta:
        """Manda la conversación y regresa la respuesta completa.

        Con `usar_herramientas=False` las herramientas se describen pero el modelo no puede
        pedirlas: tiene que contestar con texto. Sirve para cerrar cuando se llega al límite
        (la API exige seguir mandando las herramientas si el historial ya las usó).
        """
        ...

    def chat_stream(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        max_tokens: int | None = None,
        usar_herramientas: bool = True,
    ) -> AsyncIterator[Evento]:
        """Igual que `chat()`, pero entrega el texto en fragmentos y al final un `Fin`."""
        ...
