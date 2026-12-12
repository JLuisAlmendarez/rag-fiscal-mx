"""Rate limiting de Chainlit por usuario: preguntas por hora y gasto por día.

Antes de correr el agente, `revisar` dice si el usuario ya llegó a un límite (la pregunta
rechazada no llama a Claude ni cuesta nada). Al terminar, `registrar` guarda la pregunta
con su costo y su modelo en la tabla `consumo`, así que los límites sobreviven reinicios.
Los límites suman todos los modelos: el tope es del usuario, no de cada modelo.

- Preguntas por hora: ventana móvil de 60 minutos.
- Gasto por día: día del calendario en `ZONA_HORARIA` (Ciudad de México por omisión).
- `admin` no tiene límites.

El tope por pregunta (0.05 USD) es independiente: el límite diario se revisa antes de
empezar, así que la última pregunta del día puede pasarlo por lo que cueste esa pregunta.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import cast
from zoneinfo import ZoneInfo

from app.postgres import Consultas


@dataclass(frozen=True)
class Cuota:
    preguntas_hora: int = 20
    usd_dia: float = 0.10
    zona: str = "America/Mexico_City"


def revisar(
    conn: Consultas, usuario: str, rol: str, cuota: Cuota, ahora: datetime | None = None
) -> str | None:
    """None si puede preguntar; si no, el mensaje para el usuario con cuándo podrá volver."""
    if rol == "admin":
        return None
    zona = ZoneInfo(cuota.zona)
    ahora = (ahora or datetime.now(zona)).astimezone(zona)

    hace_una_hora = ahora - timedelta(hours=1)
    fila = conn.execute(
        "SELECT count(*), min(creado_en) FROM consumo "
        "WHERE usuario = %(u)s AND creado_en > %(desde)s",
        {"u": usuario, "desde": hace_una_hora},
    ).fetchone()
    n, primera = cast("tuple[int, datetime | None]", fila or (0, None))
    if n >= cuota.preguntas_hora and primera is not None:
        vuelve = (primera + timedelta(hours=1)).astimezone(zona)
        return (
            f"Llegó al límite de {cuota.preguntas_hora} preguntas por hora. "
            f"Podrá preguntar de nuevo a las {vuelve:%H:%M}."
        )

    inicio_dia = ahora.replace(hour=0, minute=0, second=0, microsecond=0)
    fila = conn.execute(
        "SELECT coalesce(sum(costo_usd), 0) FROM consumo "
        "WHERE usuario = %(u)s AND creado_en >= %(desde)s",
        {"u": usuario, "desde": inicio_dia},
    ).fetchone()
    gastado = cast("float", fila[0]) if fila else 0.0
    if gastado >= cuota.usd_dia:
        return (
            f"Llegó al límite de gasto de hoy ({cuota.usd_dia:.2f} USD). "
            "Podrá preguntar de nuevo mañana."
        )
    return None


@dataclass(frozen=True)
class Gasto:
    """Lo que costó una pregunta y con qué modelo se respondió."""

    modelo: str
    costo_usd: float
    llamadas: int = 0


def registrar(conn: Consultas, usuario: str, gasto: Gasto, cuando: datetime | None = None) -> None:
    """Guarda una pregunta respondida (o que falló a medias, con lo que alcanzó a gastar)."""
    conn.execute(
        "INSERT INTO consumo (usuario, costo_usd, llamadas, modelo, creado_en) "
        "VALUES (%(u)s, %(c)s, %(n)s, %(m)s, coalesce(%(t)s, now()))",
        {
            "u": usuario,
            "c": max(gasto.costo_usd, 0.0),
            "n": gasto.llamadas,
            "m": gasto.modelo,
            "t": cuando,
        },
    )
