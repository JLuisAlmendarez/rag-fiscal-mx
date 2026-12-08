"""Regresión contra los siete PDFs reales: artículos (o reglas), chunks y aristas de cada uno.

Los números salen del inventario completo de las 997 páginas. Si una reforma cambia
el PDF, este test avisa que hay que revisar el parser o el chunking.
Se salta si los PDFs no están en data/ (por ejemplo, en CI: no se versionan).
"""

import pytest

from app.ingest.chunks import estimar_tokens
from app.ingest.imagenes import cargar_imagenes
from app.ingest.tuberia import ARCHIVOS, IMAGENES, procesar

# clave: (artículos, derogados, chunks con máximo de 1,000 tokens, aristas, externas)
ESPERADO = {
    "CFF": (421, 84, 518, 657, 66),
    "LISR": (242, 25, 377, 677, 34),
    "LIVA": (80, 15, 96, 120, 5),
    "RCFF": (113, 0, 119, 197, 0),
    "RLISR": (313, 1, 319, 571, 7),
    "RLIVA": (84, 14, 84, 89, 1),
    # La RMF 2026 del DOF (28-12-2025): reglas en vez de artículos, aristas del fundamento.
    "RMF": (1208, 0, 1419, 4461, 439),
}


@pytest.mark.parametrize(("clave", "esperado"), list(ESPERADO.items()))
def test_tuberia_por_documento(clave: str, esperado: tuple[int, int, int, int, int]) -> None:
    ruta = ARCHIVOS[clave]
    if not ruta.exists():
        pytest.skip(f"falta {ruta}")
    doc = procesar(clave, ruta, cargar_imagenes(IMAGENES), maximo=1000)

    ids = [a.id for a in doc.articulos]
    assert (len(doc.articulos), sum(a.derogado for a in doc.articulos)) == esperado[:2]
    assert len(set(ids)) == len(ids), "hay identificadores duplicados"

    assert len(doc.chunks) == esperado[2]
    assert max(estimar_tokens(c.texto) for c in doc.chunks) <= 1000

    aristas = doc.referencias
    assert (len(aristas), sum(r.externa for r in aristas)) == esperado[3:]


def test_las_tarifas_llegan_al_chunk() -> None:
    ruta = ARCHIVOS["LISR"]
    if not ruta.exists():
        pytest.skip(f"falta {ruta}")
    doc = procesar("LISR", ruta, cargar_imagenes(IMAGENES), maximo=1000)
    art96 = " ".join(c.texto for c in doc.chunks if c.articulo == "96")
    assert "TARIFA MENSUAL" in art96
    assert "| 0.01 | 496.07 | 0.00 | 1.92 |" in art96
