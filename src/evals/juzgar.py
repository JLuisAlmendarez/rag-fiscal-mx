"""DeepEval sobre el golden set: faithfulness y answer relevancy, con Claude como juez.

Uso: `make eval-deepeval` o `uv run python -m evals.juzgar [--solo G01 G05] [--tope 0.30]`.

El agente contesta cada pregunta con su prompt de producción (sin el bloque JSON de
`eval-comparar`: aquí se juzga lo que lee el usuario) y luego el juez califica:

- **Faithfulness**: qué fracción de las afirmaciones de la respuesta se apoya en lo que le
  devolvieron las herramientas. Mide si inventa. Sin herramientas no hay contexto contra
  qué medir y el caso queda sin valor.
- **Answer relevancy**: qué fracción de la respuesta contesta la pregunta. Mide si se va
  por las ramas.

Se excluye el grupo `fuera_de_alcance` (G21 a G25): ahí lo correcto es "no lo encontré" y
ninguna de las dos métricas lo mide bien (eso ya lo califica `eval-comparar`).

El aviso legal del final se quita antes de juzgar: es obligatorio y no contesta nada, así
que bajaría la relevancia de todas las respuestas por igual.

Con Langfuse activo, cada pregunta deja su traza (etiqueta `deepeval`) y los dos scores se
cuelgan de ella. El gasto (agente + juez) se cuenta contra el tope de la corrida.
"""

import argparse
import asyncio
import statistics
import sys
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import cast

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.metrics.base_metric import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_case.llm_test_case import RetrievedContextData

from app.agente.fabrica import conectar, crear_agente
from app.agente.grafo import Estado, estado_inicial, respuesta_final
from app.agente.prompt import DISCLAIMER
from app.busqueda import Conexion
from app.config import Settings, get_settings
from app.llm import ClienteLLM, LLMError, Mensaje, ResultadoHerramienta, crear_llm
from app.observabilidad import Observador, crear_observador
from evals.comun import RESULTADOS, EscritorCsv, llave
from evals.golden import GRUPOS, Caso, cargar_golden
from evals.juez import JuezClaude

UMBRAL_FAITHFULNESS = 0.8  # provisional: se fija en la medición final
UMBRAL_RELEVANCIA = 0.7
EXCLUIDOS = {"fuera_de_alcance"}
LIMITE_VERDADES = 40  # afirmaciones que el juez extrae del contexto: acota su costo

type Agente = Callable[[str], Awaitable[Estado]]


@dataclass(frozen=True)
class Recursos:
    agente: Agente
    juez: JuezClaude
    observador: Observador


@dataclass
class Fila:
    id: str
    grupo: str
    faithfulness: float | None = None
    faithfulness_razon: str = ""
    relevancia: float | None = None
    relevancia_razon: str = ""
    llamadas: int = 0
    fragmentos: int = 0  # resultados de herramientas que se le dieron al juez como contexto
    costo_agente_usd: float = 0.0
    costo_juez_usd: float = 0.0
    error: str = ""
    pregunta: str = ""
    respuesta: str = ""


CAMPOS = [c.name for c in fields(Fila)]


def sin_aviso(respuesta: str) -> str:
    return respuesta.replace(DISCLAIMER, "").strip()


def contexto_leido(mensajes: Sequence[Mensaje]) -> list[str]:
    """Lo que le devolvieron las herramientas al agente (sin errores): contra eso se mide."""
    return [
        b.contenido
        for m in mensajes
        for b in m.bloques
        if isinstance(b, ResultadoHerramienta) and not b.es_error
    ]


def metricas(juez: JuezClaude) -> tuple[BaseMetric, BaseMetric]:
    faithfulness = FaithfulnessMetric(
        threshold=UMBRAL_FAITHFULNESS,
        model=juez,
        include_reason=True,
        truths_extraction_limit=LIMITE_VERDADES,
    )
    relevancia = AnswerRelevancyMetric(threshold=UMBRAL_RELEVANCIA, model=juez, include_reason=True)
    return faithfulness, relevancia


async def _medir(metrica: BaseMetric, caso: LLMTestCase) -> tuple[float | None, str]:
    await metrica.a_measure(caso, _show_indicator=False)  # pyright: ignore[reportUnknownMemberType]
    return metrica.score, metrica.reason or ""


async def juzgar_caso(caso: Caso, recursos: Recursos, sesion: str) -> Fila:
    agente, juez, observador = recursos.agente, recursos.juez, recursos.observador
    fila = Fila(id=caso.id, grupo=caso.grupo, pregunta=caso.pregunta)
    juez_antes, fallos_antes = juez.costo_usd, len(juez.fallos)
    traza: str | None = None
    try:
        with observador.pregunta(
            caso.pregunta, sesion=sesion, usuario="eval", etiquetas=["deepeval"]
        ) as raiz:
            final = await agente(caso.pregunta)
            respuesta = respuesta_final(final)
            raiz.cerrar(respuesta, llamadas=final["llamadas"], caso=caso.id)
            traza = raiz.traza
        fila.respuesta = sin_aviso(respuesta)
        fila.llamadas, fila.costo_agente_usd = final["llamadas"], round(final["costo_usd"], 6)
        contexto = contexto_leido(final["mensajes"])
        fila.fragmentos = len(contexto)

        faithfulness, relevancia = metricas(juez)
        prueba = LLMTestCase(
            input=caso.pregunta,
            actual_output=fila.respuesta,
            retrieval_context=cast("list[str | RetrievedContextData]", contexto),
        )
        if contexto:  # sin contexto, faithfulness no tiene contra qué medir
            fila.faithfulness, fila.faithfulness_razon = await _medir(faithfulness, prueba)
        fila.relevancia, fila.relevancia_razon = await _medir(relevancia, prueba)
    except LLMError as e:
        fila.error = f"Claude: {e}"
    except Exception as e:  # un caso que falla no detiene la corrida
        fila.error = f"{type(e).__name__}: {e}"
        if fallos := juez.fallos[fallos_antes:]:  # lo que el juez contestó y no se pudo leer
            fila.error += " | respuesta del juez: " + " || ".join(f[:300] for f in fallos)
    fila.costo_juez_usd = round(juez.costo_usd - juez_antes, 6)

    if fila.faithfulness is not None:
        observador.puntuar(traza, "faithfulness", fila.faithfulness, fila.faithfulness_razon)
    if fila.relevancia is not None:
        observador.puntuar(traza, "answer_relevancy", fila.relevancia, fila.relevancia_razon)
    return fila


def gasto(filas: Sequence[Fila]) -> float:
    return sum(f.costo_agente_usd + f.costo_juez_usd for f in filas)


def _promedio(valores: Sequence[float | None]) -> str:
    medidos = [v for v in valores if v is not None]
    return f"{statistics.mean(medidos):.2f}" if medidos else "-"


def resumen(filas: Sequence[Fila]) -> str:
    f_vals = [f.faithfulness for f in filas]
    r_vals = [f.relevancia for f in filas]
    f_ok = sum(1 for v in f_vals if v is not None and v >= UMBRAL_FAITHFULNESS)
    r_ok = sum(1 for v in r_vals if v is not None and v >= UMBRAL_RELEVANCIA)
    f_n = sum(1 for v in f_vals if v is not None)
    r_n = sum(1 for v in r_vals if v is not None)
    lineas = [
        f"faithfulness  promedio {_promedio(f_vals)}   ≥ {UMBRAL_FAITHFULNESS}: {f_ok}/{f_n}",
        f"relevancia    promedio {_promedio(r_vals)}   ≥ {UMBRAL_RELEVANCIA}: {r_ok}/{r_n}",
        f"errores {sum(bool(f.error) for f in filas)}",
        "",
        f"{'grupo':22} {'faithfulness':>12} {'relevancia':>11}",
    ]
    for grupo in GRUPOS:
        del_grupo = [f for f in filas if f.grupo == grupo]
        if del_grupo:
            lineas.append(
                f"{grupo:22} {_promedio([f.faithfulness for f in del_grupo]):>12}"
                f" {_promedio([f.relevancia for f in del_grupo]):>11}"
            )
    bajos = sorted(
        (f for f in filas if f.faithfulness is not None and f.faithfulness < UMBRAL_FAITHFULNESS),
        key=lambda f: f.faithfulness or 0,
    )
    if bajos:
        lineas += ["", "Faithfulness bajo (posibles afirmaciones sin respaldo):"]
        lineas += [f"  {f.id} {f.faithfulness:.2f}  {f.faithfulness_razon[:160]}" for f in bajos]
    agente = sum(f.costo_agente_usd for f in filas)
    juez = sum(f.costo_juez_usd for f in filas)
    lineas += ["", f"Gasto: agente {agente:.4f} + juez {juez:.4f} = {agente + juez:.4f} USD"]
    return "\n".join(lineas)


async def juzgar(
    casos: Sequence[Caso],
    recursos: Recursos,
    *,
    tope_usd: float,
    avance: Callable[[Fila], None] | None = None,
) -> tuple[list[Fila], bool]:
    """Cada caso, uno tras otro. Devuelve las filas y si se detuvo por el tope."""
    sesion = f"deepeval-{datetime.now():%Y%m%d-%H%M}"
    filas: list[Fila] = []
    for caso in casos:
        if gasto(filas) >= tope_usd:
            return filas, True
        fila = await juzgar_caso(caso, recursos, sesion)
        filas.append(fila)
        if avance:
            avance(fila)
    return filas, False


# --- Línea de comandos -------------------------------------------------------------


def _agente(settings: Settings, llm: ClienteLLM, conn: Conexion) -> Agente:
    grafo = crear_agente(settings, conn, llm)

    async def agente(pregunta: str) -> Estado:
        return cast("Estado", await grafo.ainvoke(estado_inicial(pregunta)))  # pyright: ignore[reportUnknownMemberType]

    return agente


async def _correr(
    casos: Sequence[Caso], settings: Settings, tope: float, escritor: EscritorCsv
) -> int:
    llm = crear_llm(settings)
    juez = JuezClaude(llm)
    observador = crear_observador(settings)

    def avance(f: Fila) -> None:
        escritor.escribir(asdict(f))
        estado = (
            f"ERROR {f.error[:400]}"
            if f.error
            else (
                f"faith {f.faithfulness if f.faithfulness is None else round(f.faithfulness, 2)}"
                f"  relev {f.relevancia if f.relevancia is None else round(f.relevancia, 2)}"
            )
        )
        costo = f.costo_agente_usd + f.costo_juez_usd
        print(f"  {f.id}  {estado}  ({costo:.4f} USD)")

    with conectar(settings) as conn:
        recursos = Recursos(_agente(settings, llm, conn), juez, observador)
        filas, detenida = await juzgar(casos, recursos, tope_usd=tope, avance=avance)
    observador.vaciar()
    if detenida:
        print(f"\nSe detuvo la corrida: se alcanzó el tope de {tope:g} USD.", file=sys.stderr)
    print(f"\n{resumen(filas)}\n\nCSV: {escritor.ruta}")
    return 1 if detenida else 0


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="python -m evals.juzgar", description=__doc__)
    parser.add_argument("--solo", nargs="+", metavar="ID", help="solo estos casos (G01 G05...)")
    parser.add_argument("--tope", type=float, default=settings.tope_corrida_usd, metavar="USD")
    parser.add_argument("--salida", type=Path, help="ruta del CSV (por omisión, resultados/)")
    args = parser.parse_args(argv)

    if llave(settings.anthropic_api_key) is None or llave(settings.voyage_api_key) is None:
        print("Faltan ANTHROPIC_API_KEY o VOYAGE_API_KEY en .env.", file=sys.stderr)
        return 1
    casos = [c for c in cargar_golden() if c.grupo not in EXCLUIDOS]
    if args.solo:
        if faltan := set(args.solo) - {c.id for c in casos}:
            print(f"No existen o están excluidos: {sorted(faltan)}", file=sys.stderr)
            return 1
        casos = [c for c in casos if c.id in args.solo]

    salida: Path = args.salida or RESULTADOS / f"deepeval-{datetime.now():%Y%m%d-%H%M}.csv"
    modelo = settings.anthropic_model
    print(f"{len(casos)} casos con {modelo} (agente y juez), tope {args.tope:g} USD\n")
    with EscritorCsv(salida, CAMPOS) as escritor:
        return asyncio.run(_correr(casos, settings, args.tope, escritor))


if __name__ == "__main__":
    sys.exit(main())
