# Chainlit no publica tipos completos (decoradores y user_session salen "parcialmente
# desconocidos"): solo esa regla se apaga en este archivo; el resto de strict sigue activo.
# pyright: reportUnknownMemberType=false
"""Chainlit: el agente en el navegador, con cada nodo del grafo como un paso visible.

Uso: make ui   (o: uv run chainlit run src/ui/chat.py -w)

Qué se ve por pregunta:
- Un paso por nodo, en el orden en que corre: `agente` (qué pidió, tiempo, costo y caché),
  `herramientas` (cada llamada con lo que pidió, los artículos que trajo y el texto) y,
  si hubo, `cerrar`.
- La respuesta, en streaming conforme el modelo la escribe.
- Al final: modelo, llamadas a herramientas, costo y tiempo de la pregunta.

Modelo: cada modelo del catálogo (`app.llm.modelos`) es un perfil de chat; se elige arriba
al abrir un chat y queda fijo en esa conversación (cambiarlo abre un chat nuevo). El mismo
id va a la traza de Langfuse y a la tabla `consumo`.

Entrada: usuario y contraseña (tabla `usuarios`; se crean con `make usuario`). Sin
CHAINLIT_AUTH_SECRET en el entorno, Chainlit no arranca.

Memoria: cada chat es un hilo del checkpointer de LangGraph (`thread_id` = usuario y sesión
de Chainlit), guardado en Postgres. El agente recuerda las preguntas y respuestas de los
últimos turnos (`MEMORIA_TURNOS`); un chat nuevo empieza de cero.

Conexiones: todos los chats comparten los agentes y el pool de `abrir_servicio`.

Apariencia: tema blanco y negro en `public/` (theme.json, estilos.css, logos, avatar e
íconos de los modelos) y la configuración en `.chainlit/config.toml`, los dos versionados.

El archivo no se llama app.py: Chainlit agrega esta carpeta al path y `app.py` taparía el
paquete `app`.
"""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal, cast

import chainlit as cl
from chainlit.data.base import BaseDataLayer

from app.agente import (
    Estado,
    Grafo,
    InicioNodo,
    Servicio,
    abrir_servicio,
    estado_inicial,
    respuesta_final,
)
from app.config import get_settings
from app.limites import Cuota, Gasto, registrar, revisar
from app.llm import (
    FragmentoTexto,
    LlamadaHerramienta,
    LLMError,
    Mensaje,
    Modelo,
    ResultadoHerramienta,
    Uso,
    modelo_de,
    modelos_de_chat,
)
from app.observabilidad import crear_observador
from app.tools.buscar import referencias
from app.usuarios import autenticar

type TipoPaso = Literal["llm", "tool", "run"]
TIPOS: dict[str, TipoPaso] = {"agente": "llm", "herramientas": "tool", "cerrar": "run"}
MOTIVOS = {
    "limite_llamadas": "Se alcanzó el límite de búsquedas: respondió con lo encontrado.",
    "tope_gasto": "Se alcanzó el tope de gasto por pregunta: no se gastó más.",
}


# --- Proceso ------------------------------------------------------------------------


class Proceso:
    """El servicio compartido por todos los chats. Se abre al arrancar Chainlit, o con el
    primer uso si `-w` recargó este archivo (la recarga no repite el arranque)."""

    def __init__(self) -> None:
        self._servicio: Servicio | None = None
        self._pila = AsyncExitStack[bool | None]()
        self._candado = asyncio.Lock()

    async def servicio(self) -> Servicio:
        async with self._candado:
            if self._servicio is None:
                self._servicio = await self._pila.enter_async_context(
                    abrir_servicio(get_settings())
                )
            return self._servicio

    async def cerrar(self) -> None:
        self._servicio = None
        await self._pila.aclose()


proceso = Proceso()


@cl.on_app_startup
async def arrancar() -> None:
    await proceso.servicio()


@cl.on_app_shutdown
async def apagar() -> None:
    await proceso.cerrar()


# --- Sesión -------------------------------------------------------------------------


@cl.data_layer
def sin_historial() -> BaseDataLayer:
    """Sin capa de datos: Chainlit no guarda historial de chats.

    Si no se declara, Chainlit ve DATABASE_URL (que es la base de la app) e intenta guardar
    ahí sus propias tablas con asyncpg. La memoria del agente no depende de esto: la lleva
    el checkpointer de LangGraph.
    """
    return cast("BaseDataLayer", None)


@cl.password_auth_callback
async def entrar(nombre: str, contrasena: str) -> cl.User | None:
    """Login de Chainlit: usuario y contraseña de la tabla `usuarios` (`make usuario`)."""
    base = (await proceso.servicio()).base
    # scrypt tarda ~50 ms a propósito: en un hilo, para no detener a los demás chats.
    usuario = await asyncio.to_thread(autenticar, base, nombre, contrasena)
    if usuario is None:
        return None
    return cl.User(identifier=usuario.nombre, metadata={"rol": usuario.rol})


@cl.set_chat_profiles
async def perfiles(_usuario: cl.User | None = None) -> list[cl.ChatProfile]:
    """Un perfil por modelo del catálogo; el de `ANTHROPIC_MODEL` va seleccionado."""
    por_omision = get_settings().anthropic_model
    return [
        cl.ChatProfile(
            name=m.nombre,
            markdown_description=DESCRIPCIONES.get(m.id, m.nombre),
            icon=f"/public/modelos/{m.id}.svg",
            default=m.id == por_omision,
            starters=SUGERENCIAS,
        )
        for m in modelos_de_chat()
    ]


DESCRIPCIONES = {
    "claude-haiku-5-5": "Modelo de Anthropic.",
    "gpt-6-luna": "Modelo de OpenAI.",
}

# Preguntas de ejemplo en la pantalla de inicio: una por ley y una de reglamento.
SUGERENCIAS = [
    cl.Starter(label="Tasa general del IVA", message="¿Cuál es la tasa general del IVA?"),
    cl.Starter(
        label="Aguinaldo y el ISR",
        message="¿Qué parte del aguinaldo está exenta del ISR?",
    ),
    cl.Starter(
        label="Artículo 69-B del CFF",
        message="¿Qué dice el artículo 69-B del Código Fiscal de la Federación?",
    ),
    cl.Starter(
        label="Deducciones personales",
        message=(
            "¿Qué deducciones personales puede aplicar una persona física en su declaración anual?"
        ),
    ),
]


def _modelo_elegido() -> Modelo:
    """El modelo del perfil de este chat (o el por omisión, si Chainlit no mandó perfil)."""
    perfil = cast("str | None", cl.user_session.get("chat_profile"))
    for m in modelos_de_chat():
        if m.nombre == perfil:
            return m
    return modelo_de(get_settings().anthropic_model)


@cl.on_chat_start
async def inicio() -> None:
    servicio = await proceso.servicio()
    modelo = _modelo_elegido()
    grafo = servicio.agentes.get(modelo.id)
    if grafo is None:
        motivo = servicio.no_disponibles.get(modelo.id, "el modelo no está configurado")
        await cl.Message(content=f"No pude iniciar el agente: {motivo}").send()
        return
    cl.user_session.set("grafo", grafo)
    cl.user_session.set("modelo", modelo)


# --- Una pregunta -------------------------------------------------------------------


@cl.on_message
async def pregunta(mensaje: cl.Message) -> None:
    grafo = cast("Grafo | None", cl.user_session.get("grafo"))
    modelo = cast("Modelo | None", cl.user_session.get("modelo"))
    if grafo is None or modelo is None:
        await cl.Message(content="El agente no está disponible; revise la configuración.").send()
        return
    pantalla = Pantalla()
    inicio_pregunta = perf_counter()
    final = estado_inicial(mensaje.content)
    settings = get_settings()
    observador = crear_observador(settings)
    # La persona que entró (su nombre es el user_id de Langfuse). USUARIO_LOCAL solo queda
    # por si Chainlit corre sin autenticación (desarrollo): entonces no hay límites.
    usuario_cl = cast("cl.User | None", cl.user_session.get("user"))
    usuario = usuario_cl.identifier if usuario_cl else settings.usuario_local
    metadatos = cast("dict[str, object]", usuario_cl.metadata) if usuario_cl else {}
    rol = str(metadatos.get("rol", "usuario")) if usuario_cl else "admin"
    # Como en la API, el hilo lleva el nombre del usuario: las dos guardan en la misma tabla.
    hilo = f"{usuario}:{cl.context.session.id}"
    base = (await proceso.servicio()).base
    cuota = Cuota(settings.limite_preguntas_hora, settings.limite_usd_dia, settings.zona_horaria)
    # Antes de llamar al modelo: una pregunta rechazada no cuesta nada.
    if aviso := await asyncio.to_thread(revisar, base, usuario, rol, cuota):
        await cl.Message(content=aviso).send()
        return
    try:
        # Una traza de Langfuse por pregunta; la sesión agrupa las del mismo chat.
        with observador.pregunta(
            mensaje.content,
            sesion=hilo,
            usuario=usuario,
            etiquetas=["chainlit"],
            modelo=modelo.id,
        ) as raiz:
            flujo = grafo.astream(  # pyright: ignore[reportUnknownMemberType]
                final,
                {"configurable": {"thread_id": hilo}},
                stream_mode=["custom", "updates", "values"],
                # Se guarda el estado solo al terminar la pregunta: no hace falta un
                # checkpoint por paso, y si la pregunta falla a medias no queda en el historial.
                durability="exit",
            )
            async for modo, datos in flujo:
                if modo == "custom":
                    if isinstance(datos, InicioNodo):
                        await pantalla.abrir_paso(datos.nodo)
                    elif isinstance(datos, FragmentoTexto):
                        await pantalla.escribir(datos.texto)
                elif modo == "updates":
                    for nodo, cambio in cast("dict[str, dict[str, object]]", datos).items():
                        await pantalla.cerrar_paso(nodo, cambio)
                else:
                    final = cast("Estado", datos)
            raiz.cerrar(
                respuesta_final(final),
                llamadas=final["llamadas"],
                costo_usd=final["costo_usd"],
                cierre=final["cierre"],
            )
    except LLMError as e:
        await cl.Message(content=f"Hubo un error con el modelo: {e}").send()
        return
    finally:
        # Cuenta para los límites aunque haya fallado a medias: lo gastado, gastado está.
        await asyncio.to_thread(
            registrar, base, usuario, Gasto(modelo.id, final["costo_usd"], final["llamadas"])
        )
    await pantalla.terminar(final, perf_counter() - inicio_pregunta, modelo.nombre)


@dataclass
class Pantalla:
    """Lo que se va mostrando mientras corre una pregunta."""

    paso: cl.Step | None = None
    inicio_paso: float = 0.0
    texto: cl.Message | None = None  # lo que el modelo va escribiendo en este turno
    # id de llamada → (herramienta, lo que pidió), para rotular cada resultado
    pedidas: dict[str, tuple[str, str]] = field(default_factory=lambda: {})

    async def abrir_paso(self, nodo: str) -> None:
        self.paso = cl.Step(name=nodo, type=TIPOS.get(nodo, "run"))
        self.inicio_paso = perf_counter()
        await self.paso.send()

    async def escribir(self, fragmento: str) -> None:
        if self.texto is None:
            self.texto = cl.Message(content="")
        await self.texto.stream_token(fragmento)

    async def cerrar_paso(self, nodo: str, cambio: dict[str, object]) -> None:
        if nodo == "preparar":  # recorta el historial: no se muestra como paso
            return
        if self.paso is None:  # no debería pasar: cada nodo avisa al empezar
            await self.abrir_paso(nodo)
        paso = cast("cl.Step", self.paso)
        segundos = perf_counter() - self.inicio_paso
        mensajes = cast("list[Mensaje]", cambio.get("mensajes", []))

        lineas: list[str] = []
        if motivo := cambio.get("cierre"):
            lineas.append(MOTIVOS.get(str(motivo), str(motivo)))
        pidio = False
        for m in mensajes:
            for b in m.bloques:
                if isinstance(b, LlamadaHerramienta) and m.rol == "asistente":
                    pidio = True
                    pedido = _pedido(b)
                    self.pedidas[b.id] = (b.nombre, pedido)
                    lineas.append(f"Pide `{b.nombre}`: {pedido}")
                elif isinstance(b, ResultadoHerramienta) and nodo == "herramientas":
                    await self._resultado(paso, b)
        # Lo que escribió antes de pedir herramientas no es la respuesta: sale del chat y
        # queda dentro del paso.
        if pidio and (previo := await self._quitar_texto()):
            lineas.insert(0, f"Escribió antes de pedir herramientas: {previo}")
        if nodo == "herramientas":
            lineas.append(f"{segundos:.1f} s")
        else:
            lineas.append(_metricas(segundos, cambio))
        paso.output = "\n\n".join(lineas)
        await paso.update()
        self.paso = None

    async def terminar(self, final: Estado, segundos: float, modelo: str) -> None:
        """Cierra la respuesta (o la muestra si no hubo streaming) y agrega el resumen."""
        resumen = (
            f"\n\n---\n*{modelo} · {final['llamadas']} búsquedas · "
            f"{final['costo_usd']:.4f} USD · {segundos:.1f} s*"
        )
        if self.texto is None:  # p. ej., el cierre por tope: mensaje fijo, sin streaming
            self.texto = cl.Message(content=respuesta_final(final))
            await self.texto.send()
        await self.texto.stream_token(resumen)
        await self.texto.update()

    async def _quitar_texto(self) -> str:
        if self.texto is None:
            return ""
        previo = self.texto.content.strip()
        await self.texto.remove()
        self.texto = None
        return previo

    async def _resultado(self, padre: cl.Step, r: ResultadoHerramienta) -> None:
        herramienta, pedido = self.pedidas.get(r.id, ("herramienta", ""))
        if r.es_error:
            nombre = f"{herramienta} → error"
        else:
            nombre = f"{herramienta} → {', '.join(referencias(r.contenido)) or 'nada'}"
        hijo = cl.Step(name=nombre, type="tool", parent_id=padre.id, show_input="text")
        hijo.input = pedido
        hijo.output = r.contenido
        await hijo.send()


def _pedido(llamada: LlamadaHerramienta) -> str:
    """Lo que pidió el agente, legible: «consulta» para buscar, "LISR 93" para las demás."""
    a = llamada.argumentos
    if "consulta" in a:
        return f"«{a['consulta']}»"
    if "ordenamiento" in a and "articulo" in a:
        return f"{a['ordenamiento']} {a['articulo']}"
    return str(dict(a))


def _metricas(segundos: float, cambio: dict[str, object]) -> str:
    u = cast("Uso", cambio.get("uso", Uso()))
    costo = cast("float", cambio.get("costo_usd", 0.0))
    return (
        f"{segundos:.1f} s · {costo:.5f} USD · caché leída {u.cache_lectura} · "
        f"escrita {u.cache_escritura} · salida {u.salida} tokens"
    )
