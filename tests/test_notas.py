"""Tests de separar_notas con texto real del corpus (cuerpo de las seis normas)."""

from datetime import date

import pytest

from app.ingest.notas import separar_notas

# Ejercicio en curso: mientras la función lance NotImplementedError, estos tests cuentan
# como falla esperada y el CI sigue en verde. Cualquier otro error SÍ falla.
# Borra estas líneas cuando termines la función.
pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="ejercicio en curso")


def test_quita_nota_de_articulo() -> None:
    # RLISR, final del artículo 12
    texto = (
        "Artículo 12. Para efectos de los artículos 16 y 90 de la Ley, las personas morales\n"
        "que perciban.\n"
        "Artículo reformado DOF 06-05-2016\n"
        "\n"
        "TÍTULO II"
    )
    limpio, fechas = separar_notas(texto)
    assert limpio == (
        "Artículo 12. Para efectos de los artículos 16 y 90 de la Ley, las personas morales\n"
        "que perciban.\n"
        "\n"
        "TÍTULO II"
    )
    assert fechas == [date(2016, 5, 6)]


def test_nota_con_varias_fechas() -> None:
    # LIVA, artículo 1o.
    texto = (
        "valor agregado en ningún caso se considerará que forma parte de dichos valores.\n"
        "Párrafo reformado DOF 31-12-1982, 21-11-1991, 27-03-1995, 07-12-2009\n"
        "\n"
        "El contribuyente trasladará dicho impuesto"
    )
    limpio, fechas = separar_notas(texto)
    assert limpio == (
        "valor agregado en ningún caso se considerará que forma parte de dichos valores.\n"
        "\n"
        "El contribuyente trasladará dicho impuesto"
    )
    assert fechas == [date(1982, 12, 31), date(1991, 11, 21), date(1995, 3, 27), date(2009, 12, 7)]


def test_nota_partida_en_dos_lineas() -> None:
    # LIVA, artículo 1o.-A, fracción IV: la segunda línea empieza con "Derogada DOF".
    texto = (
        "IV.  (Se deroga).\n"
        "Fracción adicionada DOF 30-12-2002. Reformada DOF 01-12-2004, 07-06-2005. "
        "Derogada DOF 11-12-2013. Adicionada DOF 09-12-2019.\n"
        "Derogada DOF 23-04-2021\n"
        "\n"
        "No efectuarán la retención"
    )
    limpio, fechas = separar_notas(texto)
    assert limpio == "IV.  (Se deroga).\n\nNo efectuarán la retención"
    assert fechas[-1] == date(2021, 4, 23)
    assert len(fechas) == 6


def test_nota_de_cantidades_actualizadas_por_la_rmf() -> None:
    # CFF: las multas se actualizan por inflación vía la Resolución Miscelánea Fiscal.
    texto = (
        "I.\n"
        "De $5,070.00 a $15,200.00, a las comprendidas en las fracciones I, II y VI.\n"
        "Multa de la fracción compilada por resolución miscelánea fiscal DOF 05-01-2022. "
        "Actualizada DOF 27-12-2022. Compilada DOF 29-12-2023,\n"
        "30-12-2024. Actualizada DOF 28-12-2025\n"
        "\n"
        "II.  De $5,400.00 a $10,780.00"
    )
    limpio, fechas = separar_notas(texto)
    assert limpio == (
        "I.\n"
        "De $5,070.00 a $15,200.00, a las comprendidas en las fracciones I, II y VI.\n"
        "\n"
        "II.  De $5,400.00 a $10,780.00"
    )
    assert fechas[0] == date(2022, 1, 5)
    assert fechas[-1] == date(2025, 12, 28)


def test_varias_notas_seguidas() -> None:
    # CFF, artículo 9o.: dos notas distintas, una tras otra.
    texto = (
        "residentes en territorio nacional.\n"
        "Párrafo reformado DOF 12-11-2021\n"
        "Reforma DOF 12-11-2021: Derogó de la fracción el entonces párrafo tercero\n"
        "\n"
        "II.  Las personas morales"
    )
    limpio, fechas = separar_notas(texto)
    assert limpio == "residentes en territorio nacional.\n\nII.  Las personas morales"
    assert fechas == [date(2021, 11, 12)]


def test_conserva_la_nota_de_la_scjn() -> None:
    # CFF, artículo 17-F: la nota de la Corte se queda; la de reforma pegada a ella, no.
    texto = (
        "general que emita dicho órgano administrativo desconcentrado.\n"
        "Párrafo declarado parcialmente inválido por sentencia de la SCJN a Acción de "
        "Inconstitucionalidad notificada para efectos legales 31-05-2023 y\n"
        "publicada DOF 04-03-2024\n"
        "Párrafo reformado DOF 07-11-2025\n"
        "\n"
        "Artículo 17-G.- Los certificados"
    )
    limpio, fechas = separar_notas(texto)
    assert limpio == (
        "general que emita dicho órgano administrativo desconcentrado.\n"
        "Párrafo declarado parcialmente inválido por sentencia de la SCJN a Acción de "
        "Inconstitucionalidad notificada para efectos legales 31-05-2023 y\n"
        "publicada DOF 04-03-2024\n"
        "\n"
        "Artículo 17-G.- Los certificados"
    )
    assert fechas == [date(2025, 11, 7)]


def test_nota_editorial_se_quita_sin_contar_sus_fechas() -> None:
    # LIVA, artículo 5o.: nota editorial de varias líneas que menciona decretos viejos.
    texto = (
        "Párrafo adicionado DOF 30-12-1980. Derogado DOF 31-12-1981\n"
        "\n"
        "Nota: El párrafo anterior que a la letra establecía: “Los contribuyentes dedicados\n"
        "derecho a devolución”, fue expresamente derogado por Decreto DOF 31-12-1981. Sin\n"
        "el mismo no hubiera sido previamente derogado.\n"
        "\n"
        "Los contribuyentes que tengan en copropiedad una negociación"
    )
    limpio, fechas = separar_notas(texto)
    assert limpio == "Los contribuyentes que tengan en copropiedad una negociación"
    assert fechas == [date(1980, 12, 30), date(1981, 12, 31)]


def test_no_confunde_textos_que_empiezan_con_articulo() -> None:
    # RLIVA: artículo derogado (texto legal) seguido de su nota.
    texto = (
        "Artículo 2. Derogado.\n"
        "Artículo derogado DOF 25-09-2014\n"
        "\n"
        "Artículo 10-A. Para efectos del artículo 2o.-A, fracción I, último párrafo de la Ley"
    )
    limpio, fechas = separar_notas(texto)
    assert limpio == (
        "Artículo 2. Derogado.\n"
        "\n"
        "Artículo 10-A. Para efectos del artículo 2o.-A, fracción I, último párrafo de la Ley"
    )
    assert fechas == [date(2014, 9, 25)]


def test_nota_con_doble_espacio_entre_palabras() -> None:
    # LISR: el único caso del corpus; lo encontró la pasada completa, no el inventario.
    texto = "VI. Las demás.\nPárrafo con fracciones  reformado DOF 08-12-2020\n\nVII."
    assert separar_notas(texto) == ("VI. Las demás.\n\nVII.", [date(2020, 12, 8)])


def test_texto_sin_notas_queda_igual() -> None:
    texto = "Artículo 1.- Para los efectos de este Reglamento se entenderá por:\n\nI.\nCódigo."
    assert separar_notas(texto) == (texto, [])
