"""Tests de limpiar_pagina con texto real del RCFF (páginas 1 a 3)."""

import pytest

from app.ingest.limpieza import limpiar_pagina

# Ejercicio en curso: mientras la función lance NotImplementedError, estos tests cuentan
# como falla esperada y el CI sigue en verde. Cualquier otro error SÍ falla.
# Borra estas líneas cuando termines la función.
pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="ejercicio en curso")

# Así devuelve PyMuPDF el inicio de la página 2 del RCFF: cada línea termina en espacio.
ENCABEZADO_PAG_2 = (
    " \n"
    "REGLAMENTO DEL CÓDIGO FISCAL DE LA FEDERACIÓN \n"
    " \n"
    "CÁMARA DE DIPUTADOS DEL H. CONGRESO DE LA UNIÓN \n"
    "Secretaría General \n"
    "Secretaría de Servicios Parlamentarios \n"
    "Nuevo Reglamento DOF 02-04-2014 \n"
    " \n"
    " \n"
    "2 de 40 \n"
    " \n"
)


def test_quita_el_encabezado() -> None:
    pagina = ENCABEZADO_PAG_2 + "Artículo 3.- Los avalúos que se practiquen \n"
    assert limpiar_pagina(pagina) == "Artículo 3.- Los avalúos que se practiquen"


def test_quita_espacios_al_final_de_cada_linea() -> None:
    pagina = ENCABEZADO_PAG_2 + "I. \nEl Instituto de Administración; \n"
    assert limpiar_pagina(pagina) == "I.\nEl Instituto de Administración;"


def test_junta_lineas_vacias_seguidas() -> None:
    pagina = ENCABEZADO_PAG_2 + "Artículo 7.- Primer párrafo. \n \n \n \nSegundo párrafo. \n"
    assert limpiar_pagina(pagina) == "Artículo 7.- Primer párrafo.\n\nSegundo párrafo."


def test_quita_lineas_vacias_al_inicio_y_al_final() -> None:
    # La página 3 trae dos líneas vacías después de "3 de 40".
    pagina = ENCABEZADO_PAG_2.replace("2 de 40", "3 de 40") + " \n \nArtículo 7.- Texto. \n \n"
    assert limpiar_pagina(pagina) == "Artículo 7.- Texto."


def test_no_borra_el_titulo_si_aparece_en_el_cuerpo() -> None:
    # En la página 1, el título del reglamento aparece otra vez justo antes del TÍTULO I.
    pagina = (
        ENCABEZADO_PAG_2.replace("2 de 40", "1 de 40")
        + "REGLAMENTO DEL CÓDIGO FISCAL DE LA FEDERACIÓN \n \nTÍTULO I \n"
    )
    assert limpiar_pagina(pagina) == "REGLAMENTO DEL CÓDIGO FISCAL DE LA FEDERACIÓN\n\nTÍTULO I"


def test_reconoce_numeros_de_pagina_de_varios_digitos() -> None:
    pagina = ENCABEZADO_PAG_2.replace("2 de 40", "127 de 312") + "Artículo 90.- Texto. \n"
    assert limpiar_pagina(pagina) == "Artículo 90.- Texto."


def test_pagina_sin_encabezado_se_deja_igual() -> None:
    assert limpiar_pagina("Artículo 1.- Texto. \n") == "Artículo 1.- Texto."
