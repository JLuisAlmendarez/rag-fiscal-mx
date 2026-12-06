"""La medición de la búsqueda (vector contra reranker) y el reranker, sin red."""

from collections.abc import Sequence
from dataclasses import dataclass

import pytest

from app.busqueda import Resultado, VoyageReranker
from evals.busqueda import correr, medir, posiciones, resumen
from evals.comun import ConfiguracionError, ErrorExternoError
from evals.golden import Caso, cargar_golden


def _caso(id_: str) -> Caso:
    return next(c for c in cargar_golden() if c.id == id_)


def _r(referencia: str, parte: int = 0) -> Resultado:
    ordenamiento, articulo = referencia.split(" ", 1)
    return Resultado(
        0, ordenamiento, "ley", articulo, parte, referencia, f"texto {referencia}", 0.5
    )


# 12 candidatos del vector para G01 (núcleo: LISR 93 y RLISR 155): LISR 93 llega en el
# lugar 9 (como artículo), RLISR 155 no llega. El reranker sube LISR 93 al primer lugar.
_VECTOR = [
    *(_r(f"LISR {n}") for n in (126, 127, 160)),
    _r("LISR 126", 1),
    *(_r(f"RLISR {n}") for n in (212, 200, 201, 202, 203)),
    _r("LISR 93", 2),
    _r("CFF 1"),
]
_RERANK = [_VECTOR[9], *_VECTOR[:9], _VECTOR[10]]


def test_posiciones() -> None:
    assert posiciones(["LISR 93", "RLISR 155"], ["CFF 1", "LISR 93"]) == {
        "LISR 93": 2,
        "RLISR 155": None,
    }


def test_medir_vector_contra_rerank() -> None:
    vector, rerank = medir(_caso("G01"), _VECTOR, _RERANK, k=5)
    assert (vector.variante, vector.hit, vector.recall, vector.mrr) == ("vector", False, 0.0, 0.0)
    assert (rerank.variante, rerank.hit, rerank.recall, rerank.mrr) == ("rerank", True, 0.5, 1.0)
    # LISR 126 aparece dos veces entre los chunks, pero es un solo artículo: LISR 93 es el 9.o
    assert vector.posiciones == "LISR 93: 9; RLISR 155: —"
    assert rerank.posiciones == "LISR 93: 1; RLISR 155: —"
    assert vector.fuera_de_candidatos == rerank.fuera_de_candidatos == "RLISR 155"
    assert rerank.top.startswith("LISR 93")


def test_correr_salta_fuera_de_alcance_y_resume() -> None:
    casos = [_caso("G01"), _caso("G21")]  # G21: predial, sin núcleo
    filas = correr(casos, lambda _p: _VECTOR, lambda _p, _r, _k: _RERANK, k=5)
    assert [(f.id, f.variante) for f in filas] == [("G01", "vector"), ("G01", "rerank")]
    texto = resumen(filas)
    assert "el reranker lo rescató    1  G01" in texto
    assert "núcleo fuera de los N     1  G01 (RLISR 155)" in texto


def test_un_error_de_voyage_queda_en_la_fila() -> None:
    def falla(_p: str) -> list[Resultado]:
        raise ErrorExternoError("Voyage: 503")

    filas = correr([_caso("G01")], falla, lambda _p, _r, _k: [], k=5)
    assert [f.error for f in filas] == ["Voyage: 503", "Voyage: 503"]
    assert "con error de API" in resumen(filas)


def test_una_llave_invalida_detiene() -> None:
    def rechaza(_p: str) -> list[Resultado]:
        raise ConfiguracionError("401")

    with pytest.raises(ConfiguracionError):
        correr([_caso("G01")], rechaza, lambda _p, _r, _k: [], k=5)


# --- VoyageReranker con un cliente falso -----------------------------------------------


@dataclass
class _Puntaje:
    index: int
    relevance_score: float


@dataclass
class _Respuesta:
    results: list[_Puntaje]
    total_tokens: int


class ClienteFalso:
    """Ordena por la longitud del documento, al revés: el más largo es el más relevante."""

    def __init__(self) -> None:
        self.documentos: list[str] = []

    def rerank(
        self, query: str, documents: list[str], model: str, top_k: int | None = None
    ) -> _Respuesta:
        self.documentos = documents
        orden = sorted(range(len(documents)), key=lambda i: -len(documents[i]))[:top_k]
        return _Respuesta([_Puntaje(i, 1 - n / 10) for n, i in enumerate(orden)], 123)


def test_voyage_reranker_reordena_y_cuenta_tokens() -> None:
    cliente = ClienteFalso()
    reranker = VoyageReranker("llave", "rerank-3", cliente=cliente)
    resultados: Sequence[Resultado] = [_r("CFF 1"), _r("LISR 151"), _r("RLISR 264")]
    top = reranker.reordenar("¿lentes?", resultados, k=2)
    assert [r.referencia for r in top] == ["RLISR 264", "LISR 151"]
    assert [r.puntaje_rerank for r in top] == [1.0, 0.9]
    assert reranker.tokens_usados == 123
    # El reranker recibe el encabezado junto con el texto.
    assert cliente.documentos[0] == "CFF 1\n\ntexto CFF 1"


def test_voyage_reranker_sin_resultados_no_llama() -> None:
    cliente = ClienteFalso()
    assert VoyageReranker("llave", "rerank-3", cliente=cliente).reordenar("x", [], k=5) == []
    assert cliente.documentos == []
