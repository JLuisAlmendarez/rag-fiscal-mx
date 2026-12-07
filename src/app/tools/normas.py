"""Herramientas sobre el texto de las normas y el grafo de referencias, con SQL directo.

- `buscar_articulo`: el texto completo de un artículo por su número (incluye derogados).
- `reglamentacion_de`: de un artículo de ley, los artículos del reglamento que lo citan.
- `ley_de`: de un artículo de reglamento, los artículos de ley que cita.

Cuando un artículo tiene muchas aristas (LISR 27 tiene 27), se incluye el texto completo de
los primeros hasta `presupuesto_tokens` y el resto se lista con la frase que los conecta;
el agente puede pedir cualquiera con `buscar_articulo`.
"""

import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import LiteralString

from app.busqueda import Conexion
from app.ingest.articulos import normalizar_articulo
from app.ingest.chunks import estimar_tokens
from app.llm import Herramienta
from app.tools.base import Ejecutor, HerramientaError

LEYES = ("CFF", "LISR", "LIVA")
REGLAMENTOS = ("RCFF", "RLISR", "RLIVA")


def _esquema(ordenamientos: Sequence[str], descripcion: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "ordenamiento": {
                "type": "string",
                "enum": list(ordenamientos),
                "description": descripcion,
            },
            "articulo": {
                "type": "string",
                "description": 'Número del artículo como en la norma: "27", "69-B", "1-A Bis".',
            },
        },
        "required": ["ordenamiento", "articulo"],
    }


BUSCAR_ARTICULO = Herramienta(
    nombre="buscar_articulo",
    descripcion=(
        "Regresa el texto completo de un artículo por su número. Úsala cuando la pregunta "
        "menciona un artículo concreto, o para leer completo un artículo que apareció en otra "
        "herramienta. Indica si el artículo está derogado."
    ),
    esquema=_esquema((*LEYES, *REGLAMENTOS), "La ley o el reglamento."),
)

REGLAMENTACION_DE = Herramienta(
    nombre="reglamentacion_de",
    descripcion=(
        "Dado un artículo de una ley (CFF, LISR o LIVA), regresa los artículos de su "
        "reglamento que lo citan, es decir, los que lo desarrollan: requisitos, montos, "
        "plazos o procedimientos que la ley deja al reglamento."
    ),
    esquema=_esquema(LEYES, "La ley."),
)

LEY_DE = Herramienta(
    nombre="ley_de",
    descripcion=(
        "Dado un artículo de un reglamento (RCFF, RLISR o RLIVA), regresa los artículos de "
        "ley que cita: la base legal que ese artículo desarrolla."
    ),
    esquema=_esquema(REGLAMENTOS, "El reglamento."),
)


@dataclass(frozen=True)
class _Arista:
    ordenamiento: str
    articulo: str
    nivel: str
    frases: str


_TEXTO: LiteralString = """
SELECT nivel, texto, derogado FROM chunks
WHERE ordenamiento = %(o)s AND articulo = %(a)s ORDER BY parte
"""

_REGLAMENTAN: LiteralString = """
SELECT r.origen_ordenamiento, r.origen_articulo, o.nivel,
       string_agg(DISTINCT r.frase, ' | ')
FROM referencias r JOIN ordenamientos o ON o.clave = r.origen_ordenamiento
WHERE r.destino_ordenamiento = %(o)s AND r.destino_articulo = %(a)s AND o.nivel = 'reglamento'
GROUP BY 1, 2, 3
"""

_CITA: LiteralString = """
SELECT r.destino_ordenamiento, r.destino_articulo, o.nivel,
       string_agg(DISTINCT r.frase, ' | ')
FROM referencias r JOIN ordenamientos o ON o.clave = r.destino_ordenamiento
WHERE r.origen_ordenamiento = %(o)s AND r.origen_articulo = %(a)s
  AND o.nivel IN ('ley', 'externa')
GROUP BY 1, 2, 3
"""


def orden_natural(articulo: str) -> tuple[int, str]:
    """ "9" antes de "27" antes de "27-A": por número y luego por el resto."""
    m = re.match(r"\d+", articulo)
    return (int(m.group()) if m else 0, articulo)


class Normas:
    """Ejecuta las tres herramientas sobre una conexión a Postgres."""

    def __init__(self, conn: Conexion, presupuesto_tokens: int = 6000) -> None:
        self._conn = conn
        self._presupuesto = presupuesto_tokens

    def herramientas(self) -> list[tuple[Herramienta, Ejecutor]]:
        return [
            (BUSCAR_ARTICULO, self.buscar_articulo),
            (REGLAMENTACION_DE, self.reglamentacion_de),
            (LEY_DE, self.ley_de),
        ]

    async def buscar_articulo(self, argumentos: dict[str, object]) -> str:
        o, a = leer_argumentos(argumentos, (*LEYES, *REGLAMENTOS))
        texto = await asyncio.to_thread(self._articulo, o, a)
        return texto or f"No existe el artículo {a} en {o} dentro del corpus."

    async def reglamentacion_de(self, argumentos: dict[str, object]) -> str:
        o, a = leer_argumentos(argumentos, LEYES)
        aristas = await asyncio.to_thread(self._aristas, _REGLAMENTAN, o, a)
        if not aristas:
            return f"Ningún artículo de reglamento cita {o} {a}."
        return await asyncio.to_thread(
            self._con_textos, f"Artículos de reglamento que citan {o} {a}", aristas
        )

    async def ley_de(self, argumentos: dict[str, object]) -> str:
        o, a = leer_argumentos(argumentos, REGLAMENTOS)
        aristas = await asyncio.to_thread(self._aristas, _CITA, o, a)
        if not aristas:
            return f"{o} {a} no cita ningún artículo de ley."
        return await asyncio.to_thread(
            self._con_textos, f"Artículos de ley que cita {o} {a}", aristas
        )

    # --- SQL (síncrono: corre en un hilo aparte) ------------------------------------

    def _articulo(self, ordenamiento: str, articulo: str) -> str | None:
        filas = self._conn.execute(_TEXTO, {"o": ordenamiento, "a": articulo}).fetchall()
        if not filas:
            return None
        nivel = str(filas[0][0])
        texto = "\n".join(str(t).strip() for _, t, _ in filas)
        derogado = " DEROGADO" if any(bool(d) for _, _, d in filas) else ""
        return f"[{ordenamiento} {articulo}] ({nivel}){derogado}\n{texto}"

    def _aristas(self, sql: LiteralString, ordenamiento: str, articulo: str) -> list[_Arista]:
        filas = self._conn.execute(sql, {"o": ordenamiento, "a": articulo}).fetchall()
        aristas = [_Arista(str(o), str(a), str(n), str(f)) for o, a, n, f in filas]
        return sorted(aristas, key=lambda x: (x.ordenamiento, orden_natural(x.articulo)))

    def _con_textos(self, titulo: str, aristas: Sequence[_Arista]) -> str:
        """Texto completo hasta el presupuesto; después, solo la lista con la frase."""
        completos: list[str] = []
        listados: list[str] = []
        usados = 0
        for x in aristas:
            if x.nivel == "externa":  # una ley fuera del corpus: no hay texto que leer
                listados.append(
                    f"- {x.ordenamiento}, artículo {x.articulo} (fuera del corpus): «{x.frases}»"
                )
                continue
            texto = (
                self._articulo(x.ordenamiento, x.articulo) if usados < self._presupuesto else None
            )
            if texto is not None and usados + estimar_tokens(texto) <= self._presupuesto:
                completos.append(texto)
                usados += estimar_tokens(texto)
            else:
                listados.append(f"- {x.ordenamiento} {x.articulo}: «{x.frases}»")
        partes = [f"{titulo}: {len(aristas)}."]
        partes += completos
        if listados:
            partes.append(
                "Sin texto, por espacio (pídelos con buscar_articulo si hacen falta):\n"
                + "\n".join(listados)
            )
        return "\n\n---\n\n".join(partes)


def leer_argumentos(argumentos: dict[str, object], validos: Sequence[str]) -> tuple[str, str]:
    ordenamiento = str(argumentos.get("ordenamiento", "")).strip().upper()
    if ordenamiento not in validos:
        raise HerramientaError(
            f"Ordenamiento inválido {ordenamiento!r}: usa uno de {', '.join(validos)}."
        )
    crudo = str(argumentos.get("articulo", "")).strip()
    crudo = re.sub(r"(?i)^art[íi]culo\s+", "", crudo)
    crudo = re.sub(r"^(\d+)[oº](?![A-Za-zÁÉÍÓÚáéíóú])", r"\1", crudo)  # "1o" → "1"
    # Una letra suelta va en mayúscula ("69-b" → "69-B"); "Bis", "Ter"... no se tocan.
    crudo = re.sub(
        r"(?<![A-Za-zÁÉÍÓÚáéíóú])([a-z])(?![A-Za-zÁÉÍÓÚáéíóú])", lambda m: m[1].upper(), crudo
    )
    try:
        return ordenamiento, normalizar_articulo(crudo)
    except ValueError:
        raise HerramientaError(f"No reconozco el artículo {crudo!r}.") from None
