"""Tests de unir_paginas y extraer_articulos con casos reales del corpus."""

from datetime import date

from app.ingest.estructura import Articulo, extraer_articulos, unir_paginas

# --- unir_paginas ---------------------------------------------------------------------


def test_une_frase_partida_entre_paginas() -> None:
    # CFF, artículo 4o.-A: la frase sigue en la página siguiente.
    paginas = [
        "de conformidad con los tratados internacionales sobre",
        "asistencia mutua en el cobro de los que México sea parte.",
    ]
    assert unir_paginas(paginas) == (
        "de conformidad con los tratados internacionales sobre\n"
        "asistencia mutua en el cobro de los que México sea parte."
    )


def test_separa_parrafos_que_terminan_al_final_de_pagina() -> None:
    paginas = ["ella realiza.", "El horario de recepción de documentos"]
    assert unir_paginas(paginas) == "ella realiza.\n\nEl horario de recepción de documentos"


def test_nota_al_final_de_pagina_no_se_pega_al_articulo_siguiente() -> None:
    # CFF: sin la línea vacía, separar_notas se tragaría el artículo 32-B Quáter.
    paginas = [
        "controladores.\nArtículo adicionado DOF 12-11-2021",
        "Artículo 32-B Quáter. Para efectos de este Código se entenderá",
    ]
    assert unir_paginas(paginas) == (
        "controladores.\nArtículo adicionado DOF 12-11-2021\n\n"
        "Artículo 32-B Quáter. Para efectos de este Código se entenderá"
    )


def test_encabezado_al_inicio_de_pagina_queda_separado() -> None:
    paginas = ["de las Personas Morales", "CAPÍTULO II\nDe las Deducciones"]
    assert unir_paginas(paginas) == "de las Personas Morales\n\nCAPÍTULO II\nDe las Deducciones"


def test_une_renglones_partidos_con_guion() -> None:
    # RCFF, artículo 10: "17-" / "H del Código".
    paginas = ["el sexto párrafo del artículo 17-\nH del Código, comenzará a computarse"]
    assert (
        unir_paginas(paginas)
        == "el sexto párrafo del artículo 17-H del Código, comenzará a computarse"
    )


def test_palabra_compuesta_partida_con_guion() -> None:
    # LIVA: el único caso que no es un identificador.
    assert unir_paginas(["destinada o utilizada para casa-\nhabitación."]) == (
        "destinada o utilizada para casa-habitación."
    )


def test_ignora_paginas_vacias() -> None:
    assert unir_paginas(["", "Artículo 1.- Texto.", ""]) == "Artículo 1.- Texto."


# --- extraer_articulos ----------------------------------------------------------------

RCFF_INICIO = """REGLAMENTO DEL CÓDIGO FISCAL DE LA FEDERACIÓN

TEXTO VIGENTE
he tenido a bien expedir el siguiente

REGLAMENTO DEL CÓDIGO FISCAL DE LA FEDERACIÓN

TÍTULO I
Disposiciones Generales

Artículo 1.- Para los efectos de este Reglamento se entenderá por:

I.
Código, el Código Fiscal de la Federación.

Artículo 2.- La obligación de presentar solicitudes.

TÍTULO II
De los Derechos y Obligaciones de los Contribuyentes

CAPÍTULO I
De los Requisitos de las Promociones

Artículo 12.- Para los efectos del artículo 18-A, fracción II del Código.

SECCIÓN I
Del Registro Federal de Contribuyentes

Artículo 22.- Para los efectos del artículo 27 del Código.

TÍTULO III
De las Facultades de las Autoridades Fiscales

Artículo 40.- Texto del artículo 40.

TRANSITORIOS

PRIMERO. El presente Reglamento entrará en vigor al día siguiente."""


def _por_id(articulos: list[Articulo]) -> dict[str, Articulo]:
    return {a.id: a for a in articulos}


def test_parte_en_articulos_y_omite_el_preambulo() -> None:
    articulos = extraer_articulos(RCFF_INICIO)
    assert [a.id for a in articulos] == ["1", "2", "12", "22", "40"]
    assert articulos[0].texto == (
        "Artículo 1.- Para los efectos de este Reglamento se entenderá por:\n\n"
        "I.\n"
        "Código, el Código Fiscal de la Federación."
    )


def test_el_encabezado_antes_del_articulo_1_cuenta() -> None:
    primero = extraer_articulos(RCFF_INICIO)[0]
    assert primero.titulo == "TÍTULO I — Disposiciones Generales"
    assert primero.capitulo is None


def test_titulo_nuevo_reinicia_capitulo_y_seccion() -> None:
    a = _por_id(extraer_articulos(RCFF_INICIO))
    assert a["22"].titulo == "TÍTULO II — De los Derechos y Obligaciones de los Contribuyentes"
    assert a["22"].capitulo == "CAPÍTULO I — De los Requisitos de las Promociones"
    assert a["22"].seccion == "SECCIÓN I — Del Registro Federal de Contribuyentes"
    assert a["40"].titulo == "TÍTULO III — De las Facultades de las Autoridades Fiscales"
    assert a["40"].capitulo is None
    assert a["40"].seccion is None


def test_el_cuerpo_termina_en_transitorios() -> None:
    ultimo = extraer_articulos(RCFF_INICIO)[-1]
    assert ultimo.texto == "Artículo 40.- Texto del artículo 40."


def test_el_cuerpo_termina_en_disposiciones_de_vigencia_temporal() -> None:
    # LISR: después del artículo 215 vienen disposiciones del decreto de 2013.
    texto = (
        "Artículo 215. Las personas morales a que se refiere este Capítulo.\n\n"
        "DISPOSICIONES DE VIGENCIA TEMPORAL DE LA LEY DEL IMPUESTO SOBRE LA\n"
        "RENTA\n\n"
        "ARTÍCULO OCTAVO. Para los efectos de lo dispuesto"
    )
    texto = "Artículo 1. Primero.\n\n" + texto
    assert [a.id for a in extraer_articulos(texto)] == ["1", "215"]
    assert extraer_articulos(texto)[-1].texto.endswith("este Capítulo.")


def test_referencia_partida_no_es_inicio_de_articulo() -> None:
    # CFF: un renglón que empieza con "Artículo 192" pero es parte de una referencia.
    texto = (
        "Artículo 191. El remate se hará conforme al\n"
        "Artículo 192 de este Código.\n\n"
        "Artículo 193. (Se deroga)"
    )
    texto = "Artículo 1. Primero.\n\n" + texto
    a = _por_id(extraer_articulos(texto))
    assert list(a) == ["1", "191", "193"]
    assert "Artículo 192 de este Código." in a["191"].texto


def test_referencia_partida_no_es_encabezado() -> None:
    # LISR: "Capítulo II de este Título." empieza un renglón, pero no es encabezado.
    texto = (
        "Artículo 1. Las personas morales a que se refiere el\n\n"
        "Capítulo II de este Título.\n\n"
        "Artículo 2. Texto."
    )
    a = _por_id(extraer_articulos(texto))
    assert "Capítulo II de este Título." in a["1"].texto
    assert a["2"].capitulo is None


def test_encabezado_sin_nombre() -> None:
    # CFF: "CAPITULO I" va directo al artículo, sin nombre.
    texto = "TITULO PRIMERO\nDisposiciones Generales\n\nCAPITULO I\n\nArtículo 1o.- Texto."
    primero = extraer_articulos(texto)[0]
    assert primero.titulo == "TITULO PRIMERO — Disposiciones Generales"
    assert primero.capitulo == "CAPITULO I"


def test_formas_reales_de_encabezado() -> None:
    texto = (
        "CAPÍTULO III BIS\nDe la prestación de servicios digitales\n\n"
        "Sección Primera\nDe los residentes en el extranjero\n\n"
        "Artículo 1o.- Texto."
    )
    primero = extraer_articulos(texto)[0]
    assert primero.capitulo == "CAPÍTULO III BIS — De la prestación de servicios digitales"
    assert primero.seccion == "Sección Primera — De los residentes en el extranjero"


def test_identificador_original_y_canonico() -> None:
    texto = "Artículo 1o.- Uno.\n\nArtículo 1o.-A BIS.- Los contribuyentes."
    segundo = extraer_articulos(texto)[1]
    assert segundo.id_original == "1o.-A BIS"
    assert segundo.id == "1-A Bis"


def test_detecta_articulos_derogados() -> None:
    texto = (
        "Artículo 1. Texto.\n\n"
        "Artículo 2. Derogado.\n\n"
        "Artículo 3.- (Se deroga).\n\n"
        "Artículo 4. Se deroga.\n\n"
        "Artículo 5. Se deroga la tasa anterior cuando así proceda."
    )
    assert [a.derogado for a in extraer_articulos(texto)] == [False, True, True, True, False]


def test_sin_articulo_1_no_hay_articulos() -> None:
    assert extraer_articulos("DECRETO\n\nARTÍCULO SÉPTIMO. Se expide la Ley") == []


def test_quita_las_notas_de_cada_articulo_y_guarda_su_fecha() -> None:
    texto = (
        "Artículo 1o.- Están obligadas al pago del impuesto.\n"
        "Párrafo reformado DOF 30-12-1980\n\n"
        "El impuesto se calculará aplicando la tasa del 16%.\n"
        "Párrafo reformado DOF 31-12-1982, 07-12-2009\n\n"
        "Artículo 2o.- Sin reformas."
    )
    primero, segundo = extraer_articulos(texto)
    assert primero.texto == (
        "Artículo 1o.- Están obligadas al pago del impuesto.\n\n"
        "El impuesto se calculará aplicando la tasa del 16%."
    )
    assert primero.ultima_reforma == date(2009, 12, 7)
    assert segundo.ultima_reforma is None


def test_nota_pegada_a_un_encabezado_no_entra_al_nombre() -> None:
    # LISR: "Capítulo adicionado DOF …" justo debajo del nombre del capítulo.
    texto = (
        "CAPÍTULO XII\nRÉGIMEN SIMPLIFICADO DE CONFIANZA DE PERSONAS MORALES\n"
        "Capítulo adicionado DOF 12-11-2021\n\n"
        "Artículo 1. Texto."
    )
    assert extraer_articulos(texto)[0].capitulo == (
        "CAPÍTULO XII — RÉGIMEN SIMPLIFICADO DE CONFIANZA DE PERSONAS MORALES"
    )
