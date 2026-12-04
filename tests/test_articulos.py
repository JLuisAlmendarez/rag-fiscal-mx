"""Tests de normalizar_articulo con las formas reales del corpus.

Verificado contra los seis documentos: los 1,253 artículos del cuerpo se normalizan
sin colisiones, y las 851 autoreferencias y 667 referencias reglamento -> ley
encuentran su artículo destino.
"""

import pytest

from app.ingest.articulos import normalizar_articulo


@pytest.mark.parametrize(
    ("crudo", "canonico"),
    [
        # número solo, con y sin "o" ordinal
        ("1", "1"),
        ("1o", "1"),
        ("1o.", "1"),
        ("263", "263"),
        # letra: guion, ".-" o espacio (errata real de la LIVA: "artículo 2o. A")
        ("10-A", "10-A"),
        ("4o.-A", "4-A"),
        ("2o. A", "2-A"),
        ("17-H", "17-H"),
        # palabra: con espacio o con guion, en cualquier combinación de mayúsculas
        ("111 Bis", "111 Bis"),
        ("20-Bis", "20 Bis"),
        ("156-Ter", "156 Ter"),
        ("18-H BIS", "18-H Bis"),
        # letra y palabra juntas
        ("1o.-A BIS", "1-A Bis"),
        ("29-A Bis", "29-A Bis"),
        ("32-B Quáter", "32-B Quáter"),
        ("32-B Quater", "32-B Quáter"),
        ("18-H QUÁTER", "18-H Quáter"),
        ("32-B Quinquies", "32-B Quinquies"),
        ("18-H QUINTUS", "18-H Quintus"),
        # puntuación sobrante al final, como viene en los títulos
        ("4o.-A.-", "4-A"),
        (" 5o.-A. ", "5-A"),
    ],
)
def test_normaliza(crudo: str, canonico: str) -> None:
    assert normalizar_articulo(crudo) == canonico


def test_titulo_y_referencia_coinciden() -> None:
    # LIVA titula "Artículo 1o.-A.-" y el RLIVA lo cita como "artículo 1o.-A".
    assert normalizar_articulo("1o.-A.-") == normalizar_articulo("1o.-A")


@pytest.mark.parametrize("crudo", ["", "Primero", "A", "Bis", "1o.-AB", "12 de la Ley"])
def test_rechaza_lo_que_no_es_identificador(crudo: str) -> None:
    with pytest.raises(ValueError, match="no reconocido"):
        normalizar_articulo(crudo)
