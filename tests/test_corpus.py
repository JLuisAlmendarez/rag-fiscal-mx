"""Regresión contra los seis PDFs reales: cuántos artículos salen de cada uno.

Los números salen del inventario completo de las 997 páginas. Si una reforma cambia
el PDF, este test avisa que hay que revisar el parser.
Se salta si los PDFs no están en data/ (por ejemplo, en CI: no se versionan).
"""

from pathlib import Path

import pymupdf  # pyright: ignore[reportMissingTypeStubs]
import pytest

from app.ingest.estructura import extraer_articulos, unir_paginas
from app.ingest.limpieza import limpiar_pagina
from app.ingest.notas import separar_notas

DATA = Path(__file__).resolve().parents[1] / "data"
ESPERADO = {
    "leyes/CFF.pdf": (421, 84),
    "leyes/LISR.pdf": (242, 25),
    "leyes/LIVA.pdf": (80, 15),
    "reglamentos/RCFF.pdf": (113, 0),
    "reglamentos/RLISR.pdf": (313, 1),
    "reglamentos/RLIVA.pdf": (84, 14),
}


def _paginas(ruta: Path) -> list[str]:
    with pymupdf.open(ruta) as doc:  # pyright: ignore[reportUnknownVariableType]
        return [limpiar_pagina(str(p.get_text())) for p in doc]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]


@pytest.mark.parametrize(("archivo", "esperado"), list(ESPERADO.items()))
def test_articulos_por_documento(archivo: str, esperado: tuple[int, int]) -> None:
    ruta = DATA / archivo
    if not ruta.exists():
        pytest.skip(f"falta {ruta}")
    texto, _ = separar_notas(unir_paginas(_paginas(ruta)))
    articulos = extraer_articulos(texto)
    ids = [a.id for a in articulos]
    assert (len(articulos), sum(a.derogado for a in articulos)) == esperado
    assert len(set(ids)) == len(ids), "hay identificadores duplicados"
