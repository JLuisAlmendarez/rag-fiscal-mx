"""El lector de la RMF con renglones armados a mano: formato → reglas y fundamento → aristas.

La regresión contra el PDF real (1,208 reglas) está en test_corpus.py.
"""

from app.ingest.chunks import partir_articulo
from app.ingest.rmf import Linea, Regla, aristas_de, extraer_reglas


def normal(texto: str, x: float = 156) -> Linea:
    return Linea(texto, x, negritas=False, cursiva=False, encabezado_de_pagina=False)


def negritas(texto: str, x: float = 156) -> Linea:
    return Linea(
        texto, x, negritas=True, cursiva=False, encabezado_de_pagina=False, con_negritas=True
    )


def cursiva(texto: str) -> Linea:
    return Linea(texto, 156, negritas=False, cursiva=True, encabezado_de_pagina=False)


def numero(texto: str) -> Linea:
    return negritas(texto, x=99)


def encabezado(texto: str, x: float = 250) -> Linea:
    return negritas(texto, x=x)


def pagina(texto: str) -> Linea:
    return Linea(texto, 274, negritas=False, cursiva=False, encabezado_de_pagina=True)


INDICE = [negritas("Glosario"), normal("1. ACFI. Administración Central…")]


def una_regla(*cuerpo: Linea) -> Regla:
    (regla,) = extraer_reglas([encabezado("Título 2. Código Fiscal de la Federación"), *cuerpo])
    return regla


# --- Estructura ---------------------------------------------------------------------


def test_regla_con_nombre_texto_y_fundamento() -> None:
    reglas = extraer_reglas(
        [
            *INDICE,
            encabezado("Título 2. Código Fiscal de la Federación"),
            encabezado("Capítulo 2.1. Disposiciones generales"),
            negritas("Cobro de créditos fiscales determinados por"),
            negritas("autoridades federales"),
            numero("2.1.1."),
            normal("Para los efectos del artículo 4o. del CFF, las autoridades"),
            normal("deberán enviar el documento."),
            cursiva("CFF 4, 17-I, RMF 2.9.3."),
        ]
    )
    assert len(reglas) == 1  # lo anterior al primer Título es índice y glosario
    r = reglas[0]
    assert r.id == "2.1.1"
    assert r.nombre == "Cobro de créditos fiscales determinados por autoridades federales"
    assert r.titulo == "Título 2. Código Fiscal de la Federación"
    assert r.capitulo == "Capítulo 2.1. Disposiciones generales"
    assert r.texto == (
        "Para los efectos del artículo 4o. del CFF, las autoridades deberán enviar el documento."
    )
    assert r.fundamento == "CFF 4, 17-I, RMF 2.9.3."
    assert r.etiqueta.startswith("Regla 2.1.1. Cobro")


def test_marca_de_fraccion_en_negritas_vuelve_al_texto() -> None:
    r = una_regla(
        negritas("Nombre"),
        numero("2.1.2."),
        normal("Deberán cumplir lo siguiente:"),
        negritas("I."),
        normal("Presentar el aviso."),
        negritas("II."),
        normal("Conservar el"),
        normal("comprobante."),
    )
    assert r.texto == (
        "Deberán cumplir lo siguiente:\n\nI. Presentar el aviso.\n\nII. Conservar el comprobante."
    )


def test_cursivas_seguidas_de_texto_eran_enfasis() -> None:
    r = una_regla(
        negritas("Nombre"),
        numero("2.1.3."),
        normal("Se usará el catálogo:"),
        cursiva("Catálogo de cambios de hardware."),
        normal("Después se envía."),
        cursiva("CFF 29"),
    )
    assert "Catálogo de cambios de hardware." in r.texto
    assert r.fundamento == "CFF 29"


def test_fundamento_que_termina_en_fuente_normal() -> None:
    r = una_regla(
        negritas("Nombre"),
        numero("2.1.26."),
        normal("Texto de la regla."),
        cursiva("CFF 32-B, LISR 90, Ley Federal de"),
        normal("Protección al Consumidor 63"),
    )
    assert r.fundamento == "CFF 32-B, LISR 90, Ley Federal de Protección al Consumidor 63"
    assert r.texto == "Texto de la regla."


def test_encabezado_largo_continua_centrado_o_en_minuscula() -> None:
    reglas = extraer_reglas(
        [
            encabezado("Título 2. Código Fiscal de la Federación"),
            encabezado(
                "Capítulo 2.7. De los Comprobantes Fiscales Digitales por Internet o Factura"
            ),
            encabezado("Electrónica", x=317),  # centrado, aunque empiece con mayúscula
            encabezado("Sección 2.7.3. De la expedición de CFDI por las ventas", x=157),
            negritas("del sector primario", x=163),  # en el margen, pero en minúscula
            negritas("Comprobación de erogaciones", x=157),
            numero("2.7.3.1."),
            normal("Texto."),
        ]
    )
    (r,) = reglas
    assert r.capitulo == (
        "Capítulo 2.7. De los Comprobantes Fiscales Digitales por Internet o Factura Electrónica"
    )
    assert r.seccion == "Sección 2.7.3. De la expedición de CFDI por las ventas del sector primario"
    assert r.nombre == "Comprobación de erogaciones"


def test_un_encabezado_nuevo_reinicia_los_de_abajo() -> None:
    reglas = extraer_reglas(
        [
            encabezado("Título 2. Código Fiscal de la Federación"),
            encabezado("Capítulo 2.7. CFDI"),
            encabezado("Sección 2.7.1. Disposiciones generales"),
            negritas("A"),
            numero("2.7.1.1."),
            normal("Texto."),
            encabezado("Título 3. Impuesto sobre la renta"),
            negritas("B"),
            numero("3.1.1."),
            normal("Texto."),
        ]
    )
    assert (reglas[1].titulo, reglas[1].capitulo, reglas[1].seccion) == (
        "Título 3. Impuesto sobre la renta",
        None,
        None,
    )


def test_encabezados_de_pagina_y_transitorios_fuera() -> None:
    reglas = extraer_reglas(
        [
            encabezado("Título 1. Disposiciones generales"),
            negritas("Nombre"),
            numero("1.1."),
            normal("Primera parte"),
            pagina("DIARIO OFICIAL"),
            pagina("Domingo 28 de diciembre de 2025"),
            normal("y segunda."),
            negritas("Transitorios", x=282),
            normal("Primero. La presente Resolución entrará en vigor…"),
        ]
    )
    (r,) = reglas
    assert r.texto == "Primera parte y segunda."


def test_renglon_cortado_con_guion_se_une_sin_espacio() -> None:
    r = una_regla(negritas("N"), numero("2.1.4."), normal("el artículo 17-"), normal("H del CFF."))
    assert r.texto == "el artículo 17-H del CFF."


def test_chunk_de_una_regla() -> None:
    r = una_regla(negritas("Nombre de la regla"), numero("2.1.5."), normal("Texto."))
    (chunk,) = partir_articulo("RMF", r)
    assert (chunk.ordenamiento, chunk.nivel, chunk.articulo) == ("RMF", "rmf", "2.1.5")
    assert chunk.encabezado == (
        "RMF › Título 2. Código Fiscal de la Federación › Regla 2.1.5. Nombre de la regla"
    )


# --- Fundamento → aristas -----------------------------------------------------------


def _destinos(fundamento: str, regla: str = "2.1.24") -> list[tuple[str, str, bool]]:
    r = Regla(regla + ".", None, None, None, "x", False, None, fundamento=fundamento)
    return [(a.destino_ordenamiento, a.destino_articulo, a.externa) for a in aristas_de(r)]


def test_aristas_del_fundamento() -> None:
    assert _destinos("CFF 32-D, RMF 2.1.36.") == [("CFF", "32-D", False), ("RMF", "2.1.36", False)]


def test_articulos_con_ordinal_y_letra_se_normalizan() -> None:
    assert _destinos("LIVA 1o.-A, 2o.-A") == [("LIVA", "1-A", False), ("LIVA", "2-A", False)]


def test_siglas_fuera_del_corpus_son_externas() -> None:
    assert _destinos("LIEPS 2, 19, RISAT 8") == [
        ("LIEPS", "2", True),
        ("LIEPS", "19", True),
        ("RISAT", "8", True),
    ]


def test_lo_que_no_es_articulo_se_ignora() -> None:
    fundamento = (
        "CFF 29, LISR 2021 112, LISR 2022 113-G, Decreto 09/12/13, Segundo Transitorio, "
        "Ley Orgánica de la Administración Pública Federal 3o., RCFF 39"
    )
    assert _destinos(fundamento) == [("CFF", "29", False), ("RCFF", "39", False)]


def test_una_regla_no_se_apunta_a_si_misma() -> None:
    assert _destinos("RMF 2.1.24., 2.1.25.") == [("RMF", "2.1.25", False)]


def test_la_frase_de_la_arista_es_el_fundamento() -> None:
    r = Regla("3.17.11.", None, None, None, "x", False, None, fundamento="LISR 93, CFF 81")
    (a, _) = aristas_de(r)
    assert (a.origen_ordenamiento, a.origen_articulo, a.frase) == (
        "RMF",
        "3.17.11",
        "LISR 93, CFF 81",
    )
