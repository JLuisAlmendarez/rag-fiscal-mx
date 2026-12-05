"""Inserción de las transcripciones de imágenes en el texto de los artículos."""

from pathlib import Path

import pytest

from app.ingest.estructura import Articulo
from app.ingest.imagenes import Imagen, ImagenError, cargar_imagenes, insertar_imagenes

YAML = Path(__file__).resolve().parents[1] / "data" / "imagenes.yaml"


def _articulo(texto: str, id_original: str = "96") -> Articulo:
    return Articulo(id_original, None, None, None, texto, derogado=False, ultima_reforma=None)


def _imagen(**cambios: object) -> Imagen:
    base: dict[str, object] = {
        "id": "LISR-96-tarifa",
        "ordenamiento": "LISR",
        "articulo": "96",
        "huella": "abc",
        "despues_de": "en un mes de calendario, la siguiente:",
        "texto": "TARIFA MENSUAL",
        "reemplaza_linea": None,
        "verificado": False,
    }
    return Imagen(**(base | cambios))  # pyright: ignore[reportArgumentType]


TEXTO = (
    "Artículo 96. La retención se calculará en un mes de calendario,\n"
    "la siguiente:\n\nQuienes hagan pagos por concepto de gratificación anual…"
)


def test_va_al_final_del_parrafo_aunque_la_frase_este_partida() -> None:
    [a] = insertar_imagenes("LISR", [_articulo(TEXTO)], [_imagen()], {"abc"})
    assert a.texto == (
        "Artículo 96. La retención se calculará en un mes de calendario,\n"
        "la siguiente:\n\nTARIFA MENSUAL\n\n"
        "Quienes hagan pagos por concepto de gratificación anual…"
    )


def test_reemplaza_la_linea_suelta() -> None:
    texto = "Artículo 77. … aplicar la siguiente fórmula:\n\nMRU\n\nDonde:"
    imagen = _imagen(
        articulo="77",
        despues_de="aplicar la siguiente fórmula:",
        texto="MRU = (D + MPI + MPI₂) − DN − AC",
        reemplaza_linea="MRU",
    )
    [a] = insertar_imagenes("LISR", [_articulo(texto, "77")], [imagen], {"abc"})
    assert a.texto.endswith("fórmula:\n\nMRU = (D + MPI + MPI₂) − DN − AC\n\nDonde:")


def test_otros_ordenamientos_no_se_tocan() -> None:
    [a] = insertar_imagenes("CFF", [_articulo(TEXTO)], [_imagen()], set())
    assert a.texto == TEXTO


@pytest.mark.parametrize(
    ("imagen", "huellas", "mensaje"),
    [
        (_imagen(), set[str](), "ya no está en el PDF"),  # la reforma cambió la tarifa
        (_imagen(articulo="97"), {"abc"}, "no existe el artículo"),
        (_imagen(despues_de="una frase que no está"), {"abc"}, "aparece 0 veces"),
        (_imagen(reemplaza_linea="MRU"), {"abc"}, "no está la línea"),
    ],
)
def test_errores(imagen: Imagen, huellas: set[str], mensaje: str) -> None:
    with pytest.raises(ImagenError, match=mensaje):
        insertar_imagenes("LISR", [_articulo(TEXTO)], [imagen], huellas)


def test_el_yaml_real_se_lee() -> None:
    imagenes = cargar_imagenes(YAML)
    assert len(imagenes) == 7
    assert {i.articulo for i in imagenes} == {"5", "77", "96", "152", "20 Ter"}
    assert all(len(i.huella) == 16 and i.texto for i in imagenes)
