"""Extracción de referencias (las aristas del grafo). Frases tomadas del corpus real."""

import pytest

from app.ingest.estructura import Articulo
from app.ingest.referencias import Referencia, extraer_referencias


def _articulo(texto: str, id_original: str = "10") -> Articulo:
    return Articulo(
        id_original=id_original,
        titulo=None,
        capitulo=None,
        seccion=None,
        texto=f"Artículo {id_original}. {texto}",
        derogado=False,
        ultima_reforma=None,
    )


def _aristas(origen: str, texto: str) -> list[tuple[str, str, bool]]:
    refs = extraer_referencias(origen, _articulo(texto))
    return [(r.destino_ordenamiento, r.destino_articulo, r.externa) for r in refs]


# --- destino: el término definido del reglamento ------------------------------------


def test_reglamento_a_su_ley_con_el_termino_definido() -> None:
    # RLISR 37 -> LISR 27: la arista que motiva el grafo
    texto = "Para los efectos del artículo 27, fracción I de la Ley, los donativos…"
    assert _aristas("RLISR", texto) == [("LISR", "27", False)]


@pytest.mark.parametrize(
    ("origen", "frase", "destino"),
    [
        ("RLIVA", "en términos del artículo 5o. de la Ley", "LIVA"),
        ("RCFF", "a que se refiere el artículo 29-A del Código", "CFF"),
        ("CFF", "previstos en el artículo 69-B de este Código", "CFF"),
    ],
)
def test_termino_definido_por_ordenamiento(origen: str, frase: str, destino: str) -> None:
    assert [d for d, _, _ in _aristas(origen, frase)] == [destino]


def test_la_ley_desde_una_ley_es_ambigua_y_no_genera_arista() -> None:
    assert _aristas("LISR", "conforme al artículo 9 de la Ley, se pagará…") == []


def test_reglamento_de_esta_ley() -> None:
    texto = "en los términos del artículo 120 del Reglamento de esta Ley."
    assert _aristas("LISR", texto) == [("RLISR", "120", False)]


# --- destino: la propia norma y la norma nombrada ----------------------------------


def test_la_propia_norma() -> None:
    assert _aristas("LISR", "lo dispuesto en el artículo 14 de esta Ley") == [("LISR", "14", False)]


def test_nombre_completo_de_una_norma_del_corpus() -> None:
    texto = "en el artículo 32-D del Código Fiscal de la Federación, el contribuyente…"
    assert _aristas("LISR", texto) == [("CFF", "32-D", False)]


def test_nombre_en_mayusculas_distintas() -> None:
    texto = "el artículo 1o. de la Ley del Impuesto Sobre la Renta"
    assert _aristas("CFF", texto) == [("LISR", "1", False)]


def test_ley_que_se_abroga_no_genera_arista() -> None:
    # decisión 7: la LISR de 2002 ya no existe en el corpus
    texto = "el artículo 109 de la Ley del Impuesto sobre la Renta que se abroga"
    assert _aristas("LISR", texto) == []


def test_norma_externa() -> None:
    texto = "el artículo 123 de la Constitución Política de los Estados Unidos Mexicanos"
    destino = "Constitución Política de los Estados Unidos Mexicanos"
    assert _aristas("LISR", texto) == [(destino, "123", True)]
    texto = "el artículo 2 de la Ley Federal de Derechos, se pagará"
    assert _aristas("LISR", texto) == [("Ley Federal de Derechos", "2", True)]


def test_sin_destino_no_hay_arista() -> None:
    assert _aristas("CFF", "como se indica en el artículo 15 y siguientes") == []


# --- la lista de artículos --------------------------------------------------------


def test_lista_con_sufijos() -> None:
    texto = (
        "artículos 32-B, fracción V, 32-B Bis, 32-B Ter, 32-B Quáter y 32-B Quinquies "
        "de este Código"
    )
    ids = [a for _, a, _ in _aristas("CFF", texto)]
    assert ids == ["32-B", "32-B Bis", "32-B Ter", "32-B Quáter", "32-B Quinquies"]


def test_rango_se_expande() -> None:
    ids = [a for _, a, _ in _aristas("LISR", "los artículos 197 al 202 de esta Ley")]
    assert ids == ["197", "198", "199", "200", "201", "202"]


def test_rango_con_letras_solo_toma_los_extremos() -> None:
    ids = [a for _, a, _ in _aristas("CFF", "los artículos 17-H a 17-K de este Código")]
    assert ids == ["17-H", "17-K"]


def test_numerales_no_son_articulos() -> None:
    texto = "artículo 4o., numerales 3 y 5o.-A de la Ley"
    ids = [a for _, a, _ in _aristas("RLIVA", texto)]
    assert ids == ["4", "5-A"]


def test_fracciones_e_incisos_no_son_articulos() -> None:
    texto = "artículo 9o., fracción IX, inciso b) y 15, fracción XII de la Ley"
    ids = [a for _, a, _ in _aristas("RLIVA", texto)]
    assert ids == ["9", "15"]


def test_numero_romano_con_punto_no_es_un_id() -> None:
    # "10. VII." no es el artículo "10-V…": la letra pide guion y no puede seguir otra letra
    ids = [a for _, a, _ in _aristas("CFF", "el artículo 10. VII. de este Código")]
    assert ids == ["10"]


def test_cuantificador() -> None:
    texto = "los artículos 26 y 27, ambos del presente Código"
    assert _aristas("CFF", texto) == [("CFF", "26", False), ("CFF", "27", False)]


# --- anáfora y forma de la arista -------------------------------------------------


def test_anafora_apunta_a_la_ultima_norma_mencionada() -> None:
    texto = (
        "el artículo 32-D del Código Fiscal de la Federación. "
        "Lo anterior, sin perjuicio del artículo 17-H del mismo"
    )
    assert _aristas("LISR", texto) == [("CFF", "32-D", False), ("CFF", "17-H", False)]


def test_anafora_a_externa_sigue_siendo_externa() -> None:
    texto = "el artículo 2 de la Ley Federal de Derechos, y el artículo 3 de la citada Ley"
    assert [e for _, _, e in _aristas("LISR", texto)] == [True, True]


def test_el_titulo_del_propio_articulo_no_es_referencia() -> None:
    assert _aristas("LISR", "Las personas morales…") == []


def test_la_arista_guarda_origen_y_frase() -> None:
    articulo = _articulo("conforme al artículo 27 de la Ley", id_original="37")
    assert extraer_referencias("RLISR", articulo) == [
        Referencia(
            origen_ordenamiento="RLISR",
            origen_articulo="37",
            destino_ordenamiento="LISR",
            destino_articulo="27",
            frase="artículo 27 de la Ley",
            externa=False,
        )
    ]


def test_sin_duplicados_dentro_de_un_articulo() -> None:
    texto = "el artículo 14 de esta Ley. Además, el artículo 14 de esta Ley"
    assert len(_aristas("LISR", texto)) == 1
