"""API privada: el mismo agente de Chainlit detrás de `POST /query`.

    curl -u jluis http://localhost:8001/query -H 'Content-Type: application/json' \\
         -d '{"pregunta": "¿Cuánto del aguinaldo no paga ISR?"}'

- Entrada: HTTP Basic con los usuarios de Chainlit (`make usuario`). Mismos roles, mismos
  límites por hora y por día, y el mismo `user_id` en Langfuse.
- Memoria: la respuesta trae `conversacion`; mandarla en la siguiente pregunta continúa el
  hilo. Cada hilo es del usuario que lo abrió: otro usuario con el mismo id abre uno nuevo.
- Respuesta: el texto, los artículos que leyó el agente, llamadas, costo y latencia.
- `GET /salud`: sin autenticación, para el healthcheck del compose.

Documentación interactiva en /docs.
"""

import asyncio
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Annotated, Protocol, cast

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

from app.agente import Estado, Grafo, estado_inicial, respuesta_final
from app.agente.fabrica import articulos_leidos, conectar, crear_agente
from app.busqueda import Conexion
from app.config import get_settings
from app.limites import Cuota, registrar, revisar
from app.llm import ConfiguracionLLMError, LLMError
from app.observabilidad import Observador, crear_observador
from app.usuarios import Usuario, autenticar

# --- Lo que la API necesita del exterior (inyectable en los tests) -----------------


class Cuentas(Protocol):
    def autenticar(self, nombre: str, contrasena: str) -> Usuario | None: ...
    def revisar(self, usuario: Usuario) -> str | None: ...
    def registrar(self, usuario: str, costo_usd: float, llamadas: int) -> None: ...
    def disponible(self) -> bool: ...


@dataclass
class CuentasPostgres:
    """Usuarios, límites y consumo en las tablas de la app (las mismas de Chainlit)."""

    conn: Conexion
    cuota: Cuota

    def autenticar(self, nombre: str, contrasena: str) -> Usuario | None:
        return autenticar(self.conn, nombre, contrasena)

    def revisar(self, usuario: Usuario) -> str | None:
        return revisar(self.conn, usuario.nombre, usuario.rol, self.cuota)

    def registrar(self, usuario: str, costo_usd: float, llamadas: int) -> None:
        registrar(self.conn, usuario, costo_usd, llamadas)

    def disponible(self) -> bool:
        try:
            self.conn.execute("SELECT 1")
        except Exception:
            return False
        return True


@dataclass
class Contexto:
    grafo: Grafo
    cuentas: Cuentas
    observador: Observador


# --- Contrato ----------------------------------------------------------------------


class Consulta(BaseModel):
    pregunta: str = Field(min_length=1, max_length=2000)
    conversacion: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="El id que devolvió una respuesta anterior, para continuar el hilo.",
    )


class Respuesta(BaseModel):
    respuesta: str
    conversacion: str
    articulos: list[str] = Field(description="Artículos que leyó el agente, en orden.")
    llamadas: int = Field(description="Llamadas a herramientas en esta pregunta.")
    costo_usd: float
    cierre: str | None = Field(description="Por qué cerró antes de tiempo, si cerró.")
    latencia_s: float


# --- App ---------------------------------------------------------------------------

basic = HTTPBasic(realm="rag-fiscal-mx")


def _contexto(request: Request) -> Contexto:
    return cast("Contexto", request.app.state.contexto)


async def _usuario(
    credenciales: Annotated[HTTPBasicCredentials, Depends(basic)],
    contexto: Annotated[Contexto, Depends(_contexto)],
) -> Usuario:
    # scrypt tarda ~50 ms a propósito: en un hilo, para no detener otras peticiones.
    usuario = await asyncio.to_thread(
        contexto.cuentas.autenticar, credenciales.username, credenciales.password
    )
    if usuario is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Usuario o contraseña incorrectos.",
            headers={"WWW-Authenticate": 'Basic realm="rag-fiscal-mx"'},
        )
    return usuario


def crear_app(contexto: Contexto | None = None) -> FastAPI:
    """La app. Sin `contexto`, se arma al arrancar con la base, Claude y Langfuse reales."""

    @asynccontextmanager
    async def ciclo(app: FastAPI) -> AsyncGenerator[None]:
        if contexto is not None:
            app.state.contexto = contexto
            yield
            return
        settings = get_settings()
        with conectar(settings) as conn:
            cuota = Cuota(
                settings.limite_preguntas_hora, settings.limite_usd_dia, settings.zona_horaria
            )
            app.state.contexto = Contexto(
                grafo=crear_agente(settings, conn, memoria=True),
                cuentas=CuentasPostgres(conn, cuota),
                observador=crear_observador(settings),
            )
            yield
            app.state.contexto.observador.vaciar()

    app = FastAPI(
        title="rag-fiscal-mx",
        description="El agente de derecho fiscal federal (CFF, LISR, LIVA y reglamentos).",
        version="0.1.0",
        lifespan=ciclo,
    )

    @app.get("/salud")
    async def salud(request: Request) -> dict[str, bool]:
        ok = await asyncio.to_thread(_contexto(request).cuentas.disponible)
        if not ok:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "La base no responde.")
        return {"ok": True}

    @app.post("/query")
    async def query(
        consulta: Consulta,
        usuario: Annotated[Usuario, Depends(_usuario)],
        contexto: Annotated[Contexto, Depends(_contexto)],
    ) -> Respuesta:
        if aviso := await asyncio.to_thread(contexto.cuentas.revisar, usuario):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, aviso)

        conversacion = consulta.conversacion or secrets.token_urlsafe(12)
        # El hilo lleva el nombre del usuario: otro usuario con el mismo id no lo lee.
        hilo = f"{usuario.nombre}:{conversacion}"
        inicio = perf_counter()
        final = estado_inicial(consulta.pregunta)
        try:
            with contexto.observador.pregunta(
                consulta.pregunta, sesion=hilo, usuario=usuario.nombre, etiquetas=["api"]
            ) as raiz:
                final = cast(
                    "Estado",
                    await contexto.grafo.ainvoke(  # pyright: ignore[reportUnknownMemberType]
                        estado_inicial(consulta.pregunta),
                        {"configurable": {"thread_id": hilo}},
                        durability="exit",
                    ),
                )
                raiz.cerrar(
                    respuesta_final(final),
                    llamadas=final["llamadas"],
                    costo_usd=final["costo_usd"],
                    cierre=final["cierre"],
                )
        except ConfiguracionLLMError as e:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e
        except LLMError as e:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Error del modelo: {e}") from e
        finally:
            await asyncio.to_thread(
                contexto.cuentas.registrar, usuario.nombre, final["costo_usd"], final["llamadas"]
            )

        return Respuesta(
            respuesta=respuesta_final(final),
            conversacion=conversacion,
            articulos=articulos_leidos(final["mensajes"]),
            llamadas=final["llamadas"],
            costo_usd=round(final["costo_usd"], 6),
            cierre=final["cierre"],
            latencia_s=round(perf_counter() - inicio, 2),
        )

    return app


app = crear_app()
