"""Mide solo la recuperación sobre el golden set: vector contra vector + reranker.

Uso: `make eval-busqueda` o `uv run python -m evals.busqueda [--solo G01 G11]`.

No llama a Claude. Por cada caso con núcleo: un embedding de la pregunta, los N chunks
más parecidos (`--candidatos`, por omisión RERANK_CANDIDATES = 30) y un rerank de esos N.
Compara dos variantes con los mismos candidatos:

- `vector`: los primeros k chunks del vector (lo que hoy recibe Claude).
- `rerank`: los primeros k después de reordenar los N con el reranker.

Además de hit, recall y MRR en el top k, registra en qué lugar quedó cada artículo del
núcleo dentro de los N candidatos. Si un artículo no aparece ni ahí, el reranker no puede
rescatarlo: el problema es la consulta (vocabulario, ambigüedad), no el orden.
"""

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from statistics import mean

import psycopg

from app.busqueda import Resultado, VoyageReranker, articulos_en_orden
from app.config import get_settings
from app.ingest.embeddings import VoyageEmbedder
from evals.comparar import metricas, seleccionar
from evals.comun import (
    RESULTADOS,
    BusquedaVoyage,
    ConfiguracionError,
    ErrorExternoError,
    EscritorCsv,
    llave,
)
from evals.golden import GRUPOS, Caso, cargar_golden

VARIANTES = ("vector", "rerank")

type Candidatos = Callable[[str], list[Resultado]]
type Reordenar = Callable[[str, Sequence[Resultado], int], list[Resultado]]


@dataclass
class FilaBusqueda:
    id: str
    grupo: str
    categoria: str
    variante: str
    nucleo: str
    hit: bool | None = None
    recall: float | None = None
    mrr: float | None = None
    top: str = ""  # artículos de los k chunks, sin repetir, en orden
    posiciones: str = ""  # lugar de cada artículo del núcleo entre los N ("—": no está)
    fuera_de_candidatos: str = ""  # artículos del núcleo que no están entre los N
    error: str = ""


CAMPOS = [c.name for c in fields(FilaBusqueda)]


def posiciones(nucleo: Sequence[str], articulos: Sequence[str]) -> dict[str, int | None]:
    """El lugar (desde 1) de cada artículo del núcleo en una lista ya sin repetir."""
    lugar = {a: i for i, a in enumerate(articulos, start=1)}
    return {a: lugar.get(a) for a in nucleo}


def _formato(lugares: Mapping[str, int | None]) -> str:
    return "; ".join(f"{a}: {'—' if p is None else p}" for a, p in lugares.items())


def medir(
    caso: Caso, candidatos: Sequence[Resultado], reordenados: Sequence[Resultado], k: int
) -> list[FilaBusqueda]:
    """Una fila por variante. `reordenados` son los mismos candidatos en el orden del reranker."""
    nucleo = caso.articulos.nucleo
    filas: list[FilaBusqueda] = []
    for variante, en_orden in (("vector", candidatos), ("rerank", reordenados)):
        top = articulos_en_orden(en_orden[:k])
        hit, recall, mrr = metricas(nucleo, top)
        lugares = posiciones(nucleo, articulos_en_orden(en_orden))
        filas.append(
            FilaBusqueda(
                id=caso.id,
                grupo=caso.grupo,
                categoria=caso.categoria,
                variante=variante,
                nucleo="; ".join(nucleo),
                hit=hit,
                recall=recall,
                mrr=mrr,
                top="; ".join(top),
                posiciones=_formato(lugares),
                fuera_de_candidatos="; ".join(a for a, p in lugares.items() if p is None),
            )
        )
    return filas


def correr(
    casos: Sequence[Caso],
    candidatos: Candidatos,
    reordenar: Reordenar,
    k: int,
    avance: Callable[[FilaBusqueda], None] | None = None,
) -> list[FilaBusqueda]:
    """Mide cada caso que tiene núcleo; los de fuera de alcance no tienen nada que buscar."""
    filas: list[FilaBusqueda] = []
    for caso in casos:
        if not caso.articulos.nucleo:
            continue
        try:
            encontrados = candidatos(caso.pregunta)
            nuevas = medir(
                caso, encontrados, reordenar(caso.pregunta, encontrados, len(encontrados)), k
            )
        except ErrorExternoError as e:
            nuevas = [
                FilaBusqueda(
                    caso.id,
                    caso.grupo,
                    caso.categoria,
                    v,
                    "; ".join(caso.articulos.nucleo),
                    error=str(e),
                )
                for v in VARIANTES
            ]
        for fila in nuevas:
            filas.append(fila)
            if avance:
                avance(fila)
    return filas


def resumen(filas: Sequence[FilaBusqueda]) -> str:
    """Métricas por variante y por grupo, y qué casos cambió el reranker."""
    validas = [f for f in filas if not f.error]
    lineas = [f"{'variante':9} {'hit@k':>7} {'recall@k':>9} {'MRR':>6}"]
    for variante in VARIANTES:
        de = [f for f in validas if f.variante == variante]
        if not de:
            continue
        recall = mean(f.recall or 0.0 for f in de)
        mrr = mean(f.mrr or 0.0 for f in de)
        hits = f"{sum(bool(f.hit) for f in de)}/{len(de)}"
        lineas.append(f"{variante:9} {hits:>7} {recall:>9.2f} {mrr:>6.2f}")

    lineas += ["", f"{'grupo':22} {'hit vector':>11} {'hit rerank':>11}"]
    for grupo in GRUPOS:
        celdas: list[str] = []
        for variante in VARIANTES:
            de = [f for f in validas if f.grupo == grupo and f.variante == variante]
            celdas.append(f"{sum(bool(f.hit) for f in de)}/{len(de)}" if de else "-")
        if any(c != "-" for c in celdas):
            lineas.append(f"{grupo:22} " + " ".join(f"{c:>11}" for c in celdas))

    vector = {f.id: f for f in validas if f.variante == "vector"}
    rerank = {f.id: f for f in validas if f.variante == "rerank"}
    comunes = sorted(vector.keys() & rerank.keys())
    rescatados = [i for i in comunes if not vector[i].hit and rerank[i].hit]
    perdidos = [i for i in comunes if vector[i].hit and not rerank[i].hit]
    fuera = [
        f"{i} ({vector[i].fuera_de_candidatos})" for i in comunes if vector[i].fuera_de_candidatos
    ]
    lineas += [
        "",
        f"el reranker lo rescató   {len(rescatados):2}  {' '.join(rescatados)}",
        f"el reranker lo perdió    {len(perdidos):2}  {' '.join(perdidos)}",
        f"núcleo fuera de los N    {len(fuera):2}  {'  '.join(fuera)}",
    ]
    if errores := [f.id for f in filas if f.error and f.variante == "vector"]:
        lineas.append(f"con error de API         {len(errores):2}  {' '.join(errores)}")
    return "\n".join(lineas)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="python -m evals.busqueda", description=__doc__)
    parser.add_argument("--solo", nargs="+", metavar="ID", help="solo estos casos (G01 G11...)")
    parser.add_argument(
        "--candidatos",
        type=int,
        default=settings.rerank_candidates,
        help="chunks del vector que pasan al reranker (por omisión, RERANK_CANDIDATES)",
    )
    parser.add_argument(
        "--k", type=int, default=settings.rerank_top_k, help="chunks del top que se miden"
    )
    parser.add_argument("--salida", type=Path, help="ruta del CSV (por omisión, resultados/)")
    args = parser.parse_args(argv)

    casos = cargar_golden()
    if args.solo and (faltan := set(args.solo) - {c.id for c in casos}):
        print(f"No existen en el golden set: {sorted(faltan)}", file=sys.stderr)
        return 1
    casos = seleccionar(casos, args.solo)
    llave_voyage = llave(settings.voyage_api_key)
    if llave_voyage is None:
        print("Falta VOYAGE_API_KEY en .env.", file=sys.stderr)
        return 1

    salida: Path = args.salida or RESULTADOS / f"busqueda-{datetime.now():%Y%m%d-%H%M}.csv"
    con_nucleo = sum(bool(c.articulos.nucleo) for c in casos)
    print(
        f"{con_nucleo} casos con núcleo; top {args.candidatos} del vector → rerank → top {args.k}\n"
    )

    embedder = VoyageEmbedder(llave_voyage, settings.voyage_model, settings.embedding_dim)
    reranker = VoyageReranker(llave_voyage, settings.voyage_rerank_model)
    with EscritorCsv(salida, CAMPOS) as csv_salida, psycopg.connect(settings.database_url) as conn:
        busqueda = BusquedaVoyage(conn, embedder, reranker)

        def avance(f: FilaBusqueda) -> None:
            csv_salida.escribir(asdict(f))
            estado = f"ERROR {f.error}" if f.error else ("hit " if f.hit else "falla")
            print(f"  {f.id} {f.variante:7} {estado}  núcleo en: {f.posiciones}")

        try:
            filas = correr(
                casos,
                lambda p: busqueda.candidatos(p, args.candidatos),
                busqueda.reordenar,
                args.k,
                avance,
            )
        except ConfiguracionError as e:
            print(f"\nSe detuvo la corrida: {e}", file=sys.stderr)
            print(f"CSV parcial ({csv_salida.filas} filas): {csv_salida.ruta}", file=sys.stderr)
            return 1

    print(f"\n{resumen(filas)}\n")
    tokens = f"{embedder.tokens_usados:,} de embeddings y {reranker.tokens_usados:,} de rerank"
    print(f"Voyage: {tokens} tokens")
    print(f"CSV: {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
