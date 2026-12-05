"""La carga a Postgres: hash, re-embebido selectivo, derogados y aristas."""

from collections.abc import Iterator, Sequence
from datetime import date
from typing import LiteralString

import psycopg
import pytest

from app.ingest.carga import TopeExcedidoError, cargar
from app.ingest.chunks import partir_articulo
from app.ingest.estructura import Articulo
from app.ingest.referencias import extraer_referencias
from app.ingest.tuberia import Documento

pytestmark = pytest.mark.integration

type Conexion = psycopg.Connection[tuple[object, ...]]


class EmbedderFalso:
    """Vectores deterministas; cuenta cuántos textos le pidieron (lo que cobraría Voyage)."""

    def __init__(self, max_tokens_por_lote: int = 100_000) -> None:
        self.textos: list[str] = []
        self.max_tokens_por_lote = max_tokens_por_lote

    def embeber_documentos(self, textos: Sequence[str]) -> list[list[float]]:
        self.textos.extend(textos)
        return [[(len(t) % 7) / 10] * 1024 for t in textos]


def _doc(clave: str, articulos: dict[str, str], derogados: Sequence[str] = ()) -> Documento:
    arts = [
        Articulo(
            id_original=i,
            titulo=None,
            capitulo=None,
            seccion=None,
            texto=f"Artículo {i}. {t}",
            derogado=i in derogados,
            ultima_reforma=date(2025, 11, 7) if i == "9" else None,
        )
        for i, t in articulos.items()
    ]
    return Documento(
        clave=clave,
        articulos=arts,
        chunks=[c for a in arts for c in partir_articulo(clave, a, maximo=1000)],
        referencias=[r for a in arts for r in extraer_referencias(clave, a)],
    )


LISR = {
    "9": "Las personas morales calcularán el impuesto sobre la renta.",
    "27": (
        "Las deducciones del artículo 9 de esta Ley, el artículo 999 de esta Ley y el "
        "artículo 2 de la Ley Federal de Derechos."
    ),
    "15": "Se deroga.",
}
RLISR = {"37": "Para los efectos del artículo 27 de la Ley, los donativos…"}


@pytest.fixture
def conn(url_migrada: str) -> Iterator[Conexion]:
    with psycopg.connect(url_migrada, autocommit=True) as c:
        _vaciar(c)
        yield c
        _vaciar(c)


def _vaciar(c: Conexion) -> None:
    c.execute("TRUNCATE chunks, referencias")
    c.execute("DELETE FROM ordenamientos WHERE nivel = 'externa'")


def _uno(c: Conexion, sql: LiteralString) -> object:
    fila = c.execute(sql).fetchone()
    assert fila is not None
    return fila[0]


def test_primera_carga(conn: Conexion) -> None:
    emb = EmbedderFalso()
    r = cargar(conn, [_doc("LISR", LISR, derogados=["15"]), _doc("RLISR", RLISR)], emb)

    assert (r.chunks_nuevos, r.embebidos) == (4, 3)  # el derogado no se embebe
    assert len(emb.textos) == 3
    assert _uno(conn, "SELECT embedding IS NULL FROM chunks WHERE articulo = '15'") is True
    assert _uno(conn, "SELECT derogado FROM chunks WHERE articulo = '15'") is True

    # LISR 27 → 9 y RLISR 37 → LISR 27 entran; LISR 27 → 999 no existe y se descarta.
    assert (r.aristas_internas, r.aristas_externas, r.aristas_descartadas) == (2, 1, 1)
    assert _uno(
        conn, "SELECT nivel FROM ordenamientos WHERE clave = 'Ley Federal de Derechos'"
    ) == ("externa")
    assert _uno(conn, "SELECT ultima_reforma FROM ordenamientos WHERE clave = 'LISR'") == date(
        2025, 11, 7
    )


def test_segunda_carga_igual_no_gasta_tokens(conn: Conexion) -> None:
    docs = [_doc("LISR", LISR, derogados=["15"]), _doc("RLISR", RLISR)]
    cargar(conn, docs, EmbedderFalso())
    emb = EmbedderFalso()
    r = cargar(conn, docs, emb)

    assert (r.chunks_iguales, r.embebidos, emb.textos) == (4, 0, [])
    assert _uno(conn, "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL") == 3
    assert _uno(conn, "SELECT count(*) FROM referencias") == 3  # sin duplicar aristas


def test_solo_se_reembebe_lo_que_cambio_y_lo_que_sobra_se_borra(conn: Conexion) -> None:
    cargar(conn, [_doc("LISR", LISR, derogados=["15"])], EmbedderFalso())
    reforma = {"9": LISR["9"] + " Se reforma.", "27": "Las deducciones del artículo 9 de esta Ley."}
    emb = EmbedderFalso()
    r = cargar(conn, [_doc("LISR", reforma)], emb)

    assert (r.chunks_cambiados, r.chunks_borrados, r.embebidos) == (2, 1, 2)
    assert _uno(conn, "SELECT count(*) FROM chunks WHERE articulo = '15'") == 0
    # nadie cita ya a la Ley Federal de Derechos: su ordenamiento externo se va
    assert _uno(conn, "SELECT count(*) FROM ordenamientos WHERE nivel = 'externa'") == 0


def test_sin_embedder_y_despues_con_embedder(conn: Conexion) -> None:
    docs = [_doc("RLISR", RLISR)]
    assert cargar(conn, docs, None).embebidos == 0
    assert _uno(conn, "SELECT embedding IS NULL FROM chunks") is True

    r = cargar(conn, docs, EmbedderFalso())  # mismo hash, pero le faltaba el vector
    assert (r.chunks_iguales, r.embebidos) == (1, 1)


def test_reembeber_todo(conn: Conexion) -> None:
    docs = [_doc("LISR", LISR, derogados=["15"])]
    cargar(conn, docs, EmbedderFalso())
    assert cargar(conn, docs, EmbedderFalso(), reembeber=True).embebidos == 2


class EmbedderQueFalla(EmbedderFalso):
    """Contesta `bien` lotes y luego truena, como un RateLimitError a media ingesta."""

    def __init__(self, bien: int) -> None:
        super().__init__(max_tokens_por_lote=1)  # un chunk por lote: 3 lotes
        self.bien = bien

    def embeber_documentos(self, textos: Sequence[str]) -> list[list[float]]:
        if self.bien == 0:
            raise RuntimeError("Voyage se cayó")
        self.bien -= 1
        return super().embeber_documentos(textos)


def test_si_voyage_falla_a_medias_lo_pagado_no_se_pierde(conn: Conexion) -> None:
    docs = [_doc("LISR", LISR, derogados=["15"]), _doc("RLISR", RLISR)]
    with pytest.raises(RuntimeError):  # el primer lote llega, el segundo truena
        cargar(conn, docs, EmbedderQueFalla(bien=1))
    assert _uno(conn, "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL") == 1
    assert _uno(conn, "SELECT count(*) FROM referencias") == 3  # la sincronización sí quedó

    emb = EmbedderFalso()
    r = cargar(conn, docs, emb)
    assert (r.embebidos, len(emb.textos), r.sin_vector) == (2, 2, 0)  # solo lo que faltaba


def test_el_tope_frena_antes_de_llamar_a_voyage(conn: Conexion) -> None:
    emb = EmbedderFalso()
    with pytest.raises(TopeExcedidoError) as e:
        cargar(conn, [_doc("LISR", LISR)], emb, tope_tokens=10)
    assert e.value.estimados > 10
    assert emb.textos == []  # no se gastó nada
    assert _uno(conn, "SELECT count(*) FROM chunks") == 3  # pero los chunks sí se cargaron


def test_sin_embedder_reporta_pendientes(conn: Conexion) -> None:
    r = cargar(conn, [_doc("LISR", LISR, derogados=["15"])], None)
    assert (r.embebidos, r.sin_vector) == (0, 2)


def test_exige_autocommit(url_migrada: str) -> None:
    with psycopg.connect(url_migrada) as c, pytest.raises(ValueError, match="autocommit"):
        cargar(c, [], None)
