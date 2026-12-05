"""Tests de partir_articulo."""

from datetime import date

from app.ingest.chunks import Chunk, estimar_tokens, partir_articulo
from app.ingest.estructura import Articulo


def _articulo(texto: str, id_original: str = "27", derogado: bool = False) -> Articulo:
    return Articulo(
        id_original=id_original,
        titulo="TÍTULO II — DE LAS PERSONAS MORALES",
        capitulo="CAPÍTULO II — DE LAS DEDUCCIONES",
        seccion=None,
        texto=texto,
        derogado=derogado,
        ultima_reforma=date(2021, 11, 12),
    )


INTRO = "Artículo 27. Las deducciones autorizadas deberán reunir los siguientes requisitos:"


def _fraccion(romano: str, palabras: int) -> str:
    return f"{romano}.\n" + " ".join(["requisito"] * palabras) + "."


ROMANOS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
LARGO = "\n\n".join([INTRO, *[_fraccion(r, 120) for r in ROMANOS]])  # ~1,800 tokens


def test_articulo_corto_es_un_solo_chunk() -> None:
    texto = "Artículo 5. Para efectos del artículo 3, fracción IV de la Ley."
    [chunk] = partir_articulo("RLISR", _articulo(texto, "5"))
    assert chunk.parte == 0
    assert chunk.total_partes == 1
    assert chunk.texto == texto
    assert chunk.nivel == "reglamento"
    assert chunk.encabezado == (
        "RLISR › TÍTULO II — DE LAS PERSONAS MORALES › CAPÍTULO II — DE LAS DEDUCCIONES › "
        "Artículo 5"
    )


def test_articulo_largo_se_parte_sin_pasar_del_maximo() -> None:
    chunks = partir_articulo("LISR", _articulo(LARGO), maximo=1000)
    assert len(chunks) > 1
    assert all(estimar_tokens(c.texto) <= 1000 for c in chunks)
    assert [c.parte for c in chunks] == list(range(len(chunks)))
    assert {c.total_partes for c in chunks} == {len(chunks)}


def test_cada_parte_despues_de_la_primera_lleva_el_primer_parrafo() -> None:
    chunks = partir_articulo("LISR", _articulo(LARGO), maximo=1000)
    assert chunks[0].texto.startswith(INTRO + "\n\nI.")
    for c in chunks[1:]:
        assert c.texto.startswith(INTRO + "\n\n[…]\n\n")


def test_los_cortes_caen_en_fracciones() -> None:
    chunks = partir_articulo("LISR", _articulo(LARGO), maximo=1000)
    for c in chunks[1:]:
        primer_bloque = c.texto.split("[…]\n\n", 1)[1]
        assert primer_bloque.split("\n", 1)[0] in {f"{r}." for r in ROMANOS}


def test_no_se_pierde_ni_se_repite_texto() -> None:
    chunks = partir_articulo("LISR", _articulo(LARGO), maximo=1000)
    reconstruido = [chunks[0].texto] + [c.texto.split("[…]\n\n", 1)[1] for c in chunks[1:]]
    assert "\n\n".join(reconstruido) == LARGO


def test_encabezado_dice_que_parte_es() -> None:
    chunks = partir_articulo("LISR", _articulo(LARGO), maximo=1000)
    assert chunks[1].encabezado.endswith(f"Artículo 27 (parte 2 de {len(chunks)})")


def test_encabezado_usa_el_identificador_como_en_la_ley() -> None:
    [chunk] = partir_articulo("LIVA", _articulo("Artículo 1o.-A BIS.- Texto.", "1o.-A BIS"))
    assert chunk.encabezado.endswith("Artículo 1o.-A BIS")
    assert chunk.articulo == "1-A Bis"


def test_conserva_derogado_y_fecha() -> None:
    [chunk] = partir_articulo("CFF", _articulo("Artículo 29-B. (Se deroga).", "29-B", True))
    assert chunk.derogado is True
    assert chunk.ultima_reforma == date(2021, 11, 12)


def test_hash_cambia_si_cambia_el_texto() -> None:
    [a] = partir_articulo("LISR", _articulo("Artículo 9. La tasa es del 30%."))
    [b] = partir_articulo("LISR", _articulo("Artículo 9. La tasa es del 32%."))
    [c] = partir_articulo("LISR", _articulo("Artículo 9. La tasa es del 30%."))
    assert a.hash != b.hash
    assert a.hash == c.hash


def test_para_embedding_incluye_el_encabezado() -> None:
    [chunk] = partir_articulo("LISR", _articulo("Artículo 9. Texto."))
    assert chunk.para_embedding.startswith("LISR › TÍTULO II")
    assert chunk.para_embedding.endswith("Artículo 9. Texto.")
    assert isinstance(chunk, Chunk)
