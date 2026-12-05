"""La tubería completa de un PDF: de páginas a artículos, chunks y referencias."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf  # pyright: ignore[reportMissingTypeStubs]

from app.ingest.chunks import Chunk, partir_articulo
from app.ingest.estructura import Articulo, extraer_articulos, unir_paginas
from app.ingest.imagenes import Imagen, huellas_del_pdf, insertar_imagenes
from app.ingest.limpieza import limpiar_pagina
from app.ingest.referencias import Referencia, extraer_referencias

DATA = Path(__file__).resolve().parents[3] / "data"
ARCHIVOS = {
    "CFF": DATA / "leyes" / "CFF.pdf",
    "LISR": DATA / "leyes" / "LISR.pdf",
    "LIVA": DATA / "leyes" / "LIVA.pdf",
    "RCFF": DATA / "reglamentos" / "RCFF.pdf",
    "RLISR": DATA / "reglamentos" / "RLISR.pdf",
    "RLIVA": DATA / "reglamentos" / "RLIVA.pdf",
}
IMAGENES = DATA / "imagenes.yaml"


@dataclass(frozen=True)
class Documento:
    clave: str
    articulos: list[Articulo]
    chunks: list[Chunk]
    referencias: list[Referencia]


def procesar(clave: str, ruta: Path, imagenes: list[Imagen], maximo: int) -> Documento:
    """limpiar → unir → artículos → imágenes → chunks y referencias."""
    with pymupdf.open(ruta) as doc:  # pyright: ignore[reportUnknownVariableType]
        paginas = [limpiar_pagina(str(p.get_text())) for p in doc]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]
    articulos = extraer_articulos(unir_paginas(paginas))
    articulos = insertar_imagenes(clave, articulos, imagenes, huellas_del_pdf(ruta))
    return Documento(
        clave=clave,
        articulos=articulos,
        chunks=[c for a in articulos for c in partir_articulo(clave, a, maximo=maximo)],
        referencias=[r for a in articulos for r in extraer_referencias(clave, a)],
    )
