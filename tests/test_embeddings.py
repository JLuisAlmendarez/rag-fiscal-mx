"""Los lotes que se mandan a Voyage."""

from app.ingest.embeddings import lotes


def test_un_lote_si_cabe() -> None:
    assert lotes(["a", "b", "c"]) == [["a", "b", "c"]]


def test_corta_por_tokens_sin_perder_el_orden() -> None:
    textos = ["x" * 42] * 5  # 10 tokens estimados cada uno
    assert lotes(textos, max_tokens=25) == [textos[:2], textos[2:4], textos[4:]]


def test_corta_por_numero_de_textos() -> None:
    assert lotes(list("abcde"), max_textos=2) == [["a", "b"], ["c", "d"], ["e"]]


def test_un_texto_mas_grande_que_el_lote_va_solo() -> None:
    assert lotes(["x" * 420, "y"], max_tokens=50) == [["x" * 420], ["y"]]


def test_vacio() -> None:
    assert lotes([]) == []
