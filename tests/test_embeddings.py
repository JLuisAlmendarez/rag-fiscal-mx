"""Los lotes que se mandan a Voyage."""

from app.ingest.embeddings import lotes, tokens_voyage


def _mismo(t: str) -> str:
    return t


def test_un_lote_si_cabe() -> None:
    assert lotes(["a", "b", "c"], _mismo) == [["a", "b", "c"]]


def test_corta_por_tokens_sin_perder_el_orden() -> None:
    textos = ["x" * 35] * 5  # 10 tokens estimados cada uno
    assert lotes(textos, _mismo, max_tokens=25) == [textos[:2], textos[2:4], textos[4:]]


def test_corta_por_numero_de_textos() -> None:
    assert lotes(list("abcde"), _mismo, max_textos=2) == [["a", "b"], ["c", "d"], ["e"]]


def test_un_texto_mas_grande_que_el_lote_va_solo() -> None:
    assert lotes(["x" * 350, "y"], _mismo, max_tokens=50) == [["x" * 350], ["y"]]


def test_agrupa_cualquier_cosa_que_tenga_texto() -> None:
    pendientes = [(1, "x" * 35), (2, "y" * 35), (3, "z")]
    assert lotes(pendientes, lambda p: p[1], max_tokens=15) == [[pendientes[0]], pendientes[1:]]


def test_vacio() -> None:
    assert lotes([], _mismo) == []


def test_la_estimacion_no_se_queda_corta() -> None:
    # Medido: 3.72 caracteres por token. Estimar con 3.5 sobreestima ~6 %.
    assert tokens_voyage("x" * 3720) >= 1000
