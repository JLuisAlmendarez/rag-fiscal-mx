"""Las tablas y fórmulas que los PDFs traen como imagen, transcritas en data/imagenes.yaml.

PyMuPDF no lee texto dentro de una imagen: sin esto, la tarifa del artículo 96 de la
LISR no llegaría a la base y el agente no podría calcular una retención.
"""

import dataclasses
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf  # pyright: ignore[reportMissingTypeStubs]
import yaml

from app.ingest.articulos import normalizar_articulo
from app.ingest.estructura import Articulo


class ImagenError(Exception):
    """La transcripción ya no corresponde al PDF: hay que revisarla antes de ingestar."""


@dataclass(frozen=True)
class Imagen:
    id: str
    ordenamiento: str
    articulo: str  # canónico
    huella: str  # sha256 (16 caracteres) de los bytes de la imagen
    despues_de: str  # frase del párrafo tras el cual va la transcripción
    texto: str
    reemplaza_linea: str | None
    verificado: bool


def cargar_imagenes(ruta: Path) -> list[Imagen]:
    entradas: list[dict[str, object]] = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    return [
        Imagen(
            id=str(e["id"]),
            ordenamiento=str(e["ordenamiento"]),
            articulo=normalizar_articulo(str(e["articulo"])),
            huella=str(e["huella"]),
            despues_de=str(e["despues_de"]),
            texto=str(e["texto"]).strip(),
            reemplaza_linea=str(e["reemplaza_linea"]) if "reemplaza_linea" in e else None,
            verificado=bool(e["verificado"]),
        )
        for e in entradas
    ]


def huellas_del_pdf(ruta: Path) -> set[str]:
    """Las huellas de todas las imágenes del PDF."""
    huellas: set[str] = set()
    with pymupdf.open(ruta) as doc:  # pyright: ignore[reportUnknownVariableType]
        for pagina in doc:  # pyright: ignore[reportUnknownVariableType]
            for imagen in pagina.get_images(full=True):  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                datos = bytes(doc.extract_image(imagen[0])["image"])  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                huellas.add(hashlib.sha256(datos).hexdigest()[:16])
    return huellas


def _insertar(texto: str, imagen: Imagen) -> str:
    # La frase puede venir partida en varias líneas: se busca palabra por palabra.
    patron = r"\s+".join(map(re.escape, imagen.despues_de.split()))
    encontradas = list(re.finditer(patron, texto))
    if len(encontradas) != 1:
        raise ImagenError(f"{imagen.id}: la frase ancla aparece {len(encontradas)} veces")

    fin_parrafo = texto.find("\n\n", encontradas[0].end())
    if fin_parrafo == -1:
        fin_parrafo = len(texto)
    antes, despues = texto[:fin_parrafo], texto[fin_parrafo:]

    if imagen.reemplaza_linea is not None:
        # El PDF dejó un pedazo de la fórmula como texto suelto ("MRU"): se quita.
        suelta = f"\n\n{imagen.reemplaza_linea}\n\n"
        if not despues.startswith(suelta):
            raise ImagenError(f"{imagen.id}: no está la línea {imagen.reemplaza_linea!r}")
        despues = "\n\n" + despues[len(suelta) :]

    return f"{antes}\n\n{imagen.texto}{despues}"


def insertar_imagenes(
    ordenamiento: str,
    articulos: list[Articulo],
    imagenes: list[Imagen],
    huellas: set[str],
) -> list[Articulo]:
    """Regresa los artículos con las transcripciones insertadas en su lugar.

    1. Cada imagen del ordenamiento tiene que seguir en el PDF (misma huella); si la
       reforma cambió la tarifa, la transcripción vieja ya no sirve y la ingesta falla.
    2. La transcripción va al final del párrafo que contiene `despues_de`.
    3. Si `reemplaza_linea` existe, la línea suelta que dejó el PDF se quita.
    """
    por_id = {a.id: a for a in articulos}
    for imagen in (i for i in imagenes if i.ordenamiento == ordenamiento):
        if imagen.huella not in huellas:
            raise ImagenError(
                f"{imagen.id}: la imagen ya no está en el PDF; vuelve a transcribirla"
            )
        articulo = por_id.get(imagen.articulo)
        if articulo is None:
            raise ImagenError(f"{imagen.id}: no existe el artículo {imagen.articulo}")
        por_id[imagen.articulo] = dataclasses.replace(
            articulo, texto=_insertar(articulo.texto, imagen)
        )
    return [por_id[a.id] for a in articulos]
