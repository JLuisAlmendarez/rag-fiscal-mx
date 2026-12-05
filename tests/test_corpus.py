"""Regresión contra los seis PDFs reales: artículos, chunks y aristas de cada uno.

Los números salen del inventario completo de las 997 páginas. Si una reforma cambia
el PDF, este test avisa que hay que revisar el parser o el chunking.
Se salta si los PDFs no están en data/ (por ejemplo, en CI: no se versionan).
"""

from pathlib import Path

import pymupdf  # pyright: ignore[reportMissingTypeStubs]
import pytest

from app.ingest.chunks import estimar_tokens, partir_articulo
from app.ingest.estructura import extraer_articulos, unir_paginas
from app.ingest.limpieza import limpiar_pagina
from app.ingest.referencias import extraer_referencias

DATA = Path(__file__).resolve().parents[1] / "data"
# archivo: (artículos, derogados, chunks con máximo de 1,000 tokens, aristas, externas)
ESPERADO = {
    "leyes/CFF.pdf": (421, 84, 518, 657, 66),
    "leyes/LISR.pdf": (242, 25, 377, 677, 34),
    "leyes/LIVA.pdf": (80, 15, 96, 120, 5),
    "reglamentos/RCFF.pdf": (113, 0, 119, 197, 0),
    "reglamentos/RLISR.pdf": (313, 1, 319, 571, 7),
    "reglamentos/RLIVA.pdf": (84, 14, 84, 89, 1),
}


def _paginas(ruta: Path) -> list[str]:
    with pymupdf.open(ruta) as doc:  # pyright: ignore[reportUnknownVariableType]
        return [limpiar_pagina(str(p.get_text())) for p in doc]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]


@pytest.mark.parametrize(("archivo", "esperado"), list(ESPERADO.items()))
def test_articulos_y_chunks_por_documento(
    archivo: str, esperado: tuple[int, int, int, int, int]
) -> None:
    ruta = DATA / archivo
    if not ruta.exists():
        pytest.skip(f"falta {ruta}")
    articulos = extraer_articulos(unir_paginas(_paginas(ruta)))
    ids = [a.id for a in articulos]
    assert (len(articulos), sum(a.derogado for a in articulos)) == esperado[:2]
    assert len(set(ids)) == len(ids), "hay identificadores duplicados"

    clave = Path(archivo).stem
    chunks = [c for a in articulos for c in partir_articulo(clave, a, maximo=1000)]
    assert len(chunks) == esperado[2]
    assert max(estimar_tokens(c.texto) for c in chunks) <= 1000

    aristas = [r for a in articulos for r in extraer_referencias(clave, a)]
    assert (len(aristas), sum(r.externa for r in aristas)) == esperado[3:]
