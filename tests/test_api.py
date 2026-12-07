"""La API con un agente, cuentas y Langfuse falsos: sin red ni base."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient

from app.agente import construir_grafo, crear_memoria
from app.api import Contexto, crear_app
from app.limites import Gasto
from app.llm import Evento, ExternoLLMError, Mensaje, Respuesta
from app.observabilidad import Observador
from app.usuarios import Usuario
from tests.test_grafo import BUSCAR, LLMFalso, pide, texto

USUARIOS = {
    "ana": ("prueba-123", Usuario("ana", "usuario")),
    "beto": ("prueba-123", Usuario("beto", "usuario")),
}


@dataclass
class CuentasFalsas:
    bloqueo: str | None = None
    registros: list[tuple[str, float, int, str]] = field(
        default_factory=lambda: []
    )  # usuario, costo, llamadas, modelo
    base_ok: bool = True

    def autenticar(self, nombre: str, contrasena: str) -> Usuario | None:
        guardado = USUARIOS.get(nombre)
        return guardado[1] if guardado and guardado[0] == contrasena else None

    def revisar(self, usuario: Usuario) -> str | None:
        return self.bloqueo

    def registrar(self, usuario: str, gasto: Gasto) -> None:
        self.registros.append((usuario, gasto.costo_usd, gasto.llamadas, gasto.modelo))

    def disponible(self) -> bool:
        return self.base_ok


async def buscar(argumentos: dict[str, object]) -> str:
    return "[LISR 93] (ley) Artículo 93\n…\n\n---\n\n[RLISR 151] (reglamento) Artículo 151"


HAIKU, LUNA = "claude-haiku-5-5", "gpt-6-luna"


def _cliente(
    respuestas: list[Respuesta], cuentas: CuentasFalsas | None = None
) -> tuple[TestClient, LLMFalso]:
    """Solo Haiku disponible; Luna, sin llave."""
    llm = LLMFalso(respuestas)
    grafo = construir_grafo(llm, [(BUSCAR, buscar)], "sistema", None, crear_memoria())
    contexto = Contexto(
        {HAIKU: grafo},
        cuentas or CuentasFalsas(),
        Observador(),
        por_omision=HAIKU,
        no_disponibles={LUNA: "Falta OPENAI_API_KEY en .env."},
    )
    return TestClient(crear_app(contexto)), llm


def _dos_modelos(
    haiku: list[Respuesta], luna: list[Respuesta]
) -> tuple[TestClient, LLMFalso, LLMFalso, CuentasFalsas]:
    """Los dos modelos, con la memoria compartida como en la API real."""
    memoria = crear_memoria()
    llm_h, llm_l = LLMFalso(haiku), LLMFalso(luna)
    agentes = {
        HAIKU: construir_grafo(llm_h, [(BUSCAR, buscar)], "s", None, memoria),
        LUNA: construir_grafo(llm_l, [(BUSCAR, buscar)], "s", None, memoria),
    }
    cuentas = CuentasFalsas()
    contexto = Contexto(agentes, cuentas, Observador(), por_omision=HAIKU)
    return TestClient(crear_app(contexto)), llm_h, llm_l, cuentas


@pytest.fixture
def ana() -> tuple[str, str]:
    return ("ana", "prueba-123")


def test_query_responde_con_articulos_costo_y_conversacion(ana: tuple[str, str]) -> None:
    cuentas = CuentasFalsas()
    cliente, _ = _cliente([pide("aguinaldo"), texto("Hasta 30 días.", costo=0.002)], cuentas)
    with cliente as c:
        r = c.post("/query", json={"pregunta": "¿Aguinaldo exento?"}, auth=ana)
    assert r.status_code == 200
    datos = r.json()
    assert datos["respuesta"] == "Hasta 30 días."
    assert datos["articulos"] == ["LISR 93", "RLISR 151"]
    assert datos["llamadas"] == 1
    assert datos["costo_usd"] == pytest.approx(0.003)
    assert datos["cierre"] is None
    assert datos["conversacion"]
    assert datos["modelo"] == HAIKU  # sin pedir modelo, el por omisión
    assert cuentas.registros == [("ana", pytest.approx(0.003), 1, HAIKU)]


def test_la_conversacion_continua_el_hilo(ana: tuple[str, str]) -> None:
    cliente, llm = _cliente([texto("R1"), texto("R2")])
    with cliente as c:
        primera = c.post("/query", json={"pregunta": "P1"}, auth=ana).json()
        c.post("/query", json={"pregunta": "P2", "conversacion": primera["conversacion"]}, auth=ana)
        vistos, _ = llm.llamadas[1]
    assert [m.rol for m in vistos] == ["usuario", "asistente", "usuario"]
    assert vistos[-1] == Mensaje.usuario("P2")


def test_otro_usuario_no_lee_el_hilo_ajeno(ana: tuple[str, str]) -> None:
    cliente, llm = _cliente([texto("R1"), texto("R2")])
    with cliente as c:
        primera = c.post("/query", json={"pregunta": "P1 secreta"}, auth=ana).json()
        cuerpo = {"pregunta": "P2", "conversacion": primera["conversacion"]}
        c.post("/query", json=cuerpo, auth=("beto", "prueba-123"))
        vistos, _ = llm.llamadas[1]
    assert vistos == [Mensaje.usuario("P2")]  # beto no ve la pregunta de ana


def test_sin_conversacion_cada_pregunta_es_nueva(ana: tuple[str, str]) -> None:
    cliente, llm = _cliente([texto("R1"), texto("R2")])
    with cliente as c:
        a = c.post("/query", json={"pregunta": "P1"}, auth=ana).json()
        b = c.post("/query", json={"pregunta": "P2"}, auth=ana).json()
        vistos, _ = llm.llamadas[1]
    assert a["conversacion"] != b["conversacion"]
    assert vistos == [Mensaje.usuario("P2")]


@pytest.mark.parametrize("auth", [("ana", "mala"), ("nadie", "prueba-123"), ("", "")])
def test_sin_credenciales_validas_401(auth: tuple[str, str]) -> None:
    cliente, llm = _cliente([texto("no debería llamarse")])
    with cliente as c:
        r = c.post("/query", json={"pregunta": "P"}, auth=auth)
        assert llm.llamadas == []
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Basic")


def test_limite_429_sin_llamar_a_claude(ana: tuple[str, str]) -> None:
    cuentas = CuentasFalsas(bloqueo="Llegó al límite de 20 preguntas por hora.")
    cliente, llm = _cliente([texto("no debería llamarse")], cuentas)
    with cliente as c:
        r = c.post("/query", json={"pregunta": "P"}, auth=ana)
        assert llm.llamadas == []
    assert r.status_code == 429
    assert "20 preguntas" in r.json()["detail"]
    assert cuentas.registros == []  # lo rechazado no cuenta


@pytest.mark.parametrize(
    "cuerpo",
    [
        {"pregunta": ""},
        {"pregunta": "x" * 2001},
        {},
        {"pregunta": "P", "conversacion": "../otro-usuario"},
        {"pregunta": "P", "modelo": "gpt-4o"},
        {"pregunta": "P", "modelo": "claude-sonnet-5-5"},  # existe, pero no se ofrece
    ],
)
def test_cuerpo_invalido_422(ana: tuple[str, str], cuerpo: dict[str, str]) -> None:
    cliente, _ = _cliente([])
    with cliente as c:
        assert c.post("/query", json=cuerpo, auth=ana).status_code == 422


class LLMQueFalla:
    """Anthropic saturado: el stream falla antes del primer evento."""

    modelo = "falso"

    async def chat(self, **_: object) -> Respuesta:
        raise ExternoLLMError("529 overloaded")

    async def chat_stream(self, **_: object) -> AsyncIterator[Evento]:
        raise ExternoLLMError("529 overloaded")
        yield  # pragma: no cover - lo vuelve generador


def test_error_del_modelo_502_y_cuenta_lo_gastado(ana: tuple[str, str]) -> None:
    cuentas = CuentasFalsas()
    grafo = construir_grafo(LLMQueFalla(), [(BUSCAR, buscar)], "s", None, crear_memoria())
    contexto = Contexto({HAIKU: grafo}, cuentas, Observador(), por_omision=HAIKU)
    with TestClient(crear_app(contexto)) as c:
        r = c.post("/query", json={"pregunta": "P"}, auth=ana)
    assert r.status_code == 502
    assert cuentas.registros == [("ana", 0.0, 0, HAIKU)]


# --- Elegir modelo -------------------------------------------------------------------


def test_el_campo_modelo_elige_el_agente(ana: tuple[str, str]) -> None:
    cliente, llm_h, _, cuentas = _dos_modelos([], [texto("Soy Luna.", costo=0.001)])
    with cliente as c:
        r = c.post("/query", json={"pregunta": "P", "modelo": LUNA}, auth=ana).json()
    assert r["modelo"] == LUNA
    assert r["respuesta"] == "Soy Luna."
    assert llm_h.llamadas == []
    assert cuentas.registros == [("ana", pytest.approx(0.001), 0, LUNA)]


def test_la_conversacion_sobrevive_al_cambio_de_modelo(ana: tuple[str, str]) -> None:
    cliente, _, llm_l, _ = _dos_modelos([texto("R1")], [texto("R2")])
    with cliente as c:
        primera = c.post("/query", json={"pregunta": "P1"}, auth=ana).json()
        cuerpo = {"pregunta": "P2", "conversacion": primera["conversacion"], "modelo": LUNA}
        c.post("/query", json=cuerpo, auth=ana)
        vistos, _ = llm_l.llamadas[0]
    assert [m.rol for m in vistos] == ["usuario", "asistente", "usuario"]


def test_modelo_sin_llave_503_sin_gastar(ana: tuple[str, str]) -> None:
    cuentas = CuentasFalsas()
    cliente, llm = _cliente([texto("no debería llamarse")], cuentas)
    with cliente as c:
        r = c.post("/query", json={"pregunta": "P", "modelo": LUNA}, auth=ana)
    assert r.status_code == 503
    assert "OPENAI_API_KEY" in r.json()["detail"]
    assert llm.llamadas == []
    assert cuentas.registros == []


def test_sin_encabezado_de_autenticacion_401() -> None:
    cliente, _ = _cliente([])
    with cliente as c:
        assert c.post("/query", json={"pregunta": "P"}).status_code == 401


def test_salud() -> None:
    cliente, _ = _cliente([])
    with cliente as c:
        assert c.get("/salud").json() == {"ok": True}
    cliente, _ = _cliente([], CuentasFalsas(base_ok=False))
    with cliente as c:
        assert c.get("/salud").status_code == 503
