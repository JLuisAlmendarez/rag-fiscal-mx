"""El golden set: esquema, coherencia de cada caso y citas comprobadas contra el corpus."""

import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.ingest.estructura import Articulo
from app.ingest.imagenes import cargar_imagenes
from app.ingest.tuberia import ARCHIVOS, IMAGENES, procesar
from evals.golden import Caso, cargar_golden, separar_referencia


def _caso(**cambios: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "G99",
        "pregunta": "¿Cuál es la tasa general del IVA?",
        "categoria": "ley",
        "estilo": "precisa",
        "articulos": {"nucleo": ["LIVA 1"]},
        "respuesta": {"tipo": "dato", "valores": [{"valor": 16, "unidad": "%"}]},
        "evidencia": [{"articulo": "LIVA 1", "cita": "la tasa del 16%"}],
    }
    return base | cambios


# --- Esquema (sin PDFs) ------------------------------------------------------------


def test_caso_valido() -> None:
    caso = Caso.model_validate(_caso())
    assert caso.articulos.todos == ["LIVA 1"]


@pytest.mark.parametrize(
    ("referencia", "esperado"),
    [
        ("LISR 151", ("LISR", "151")),
        ("RLIVA 10-A", ("RLIVA", "10-A")),
        ("CFF 69-B", ("CFF", "69-B")),
    ],
)
def test_separar_referencia(referencia: str, esperado: tuple[str, str]) -> None:
    assert separar_referencia(referencia) == esperado


@pytest.mark.parametrize("referencia", ["LIVA 1o", "LEY 5", "LISR", "lisr 151", "CFF 20-Bis"])
def test_referencia_no_canonica_o_desconocida(referencia: str) -> None:
    with pytest.raises(ValueError):
        separar_referencia(referencia)


def test_categoria_debe_coincidir_con_el_nucleo() -> None:
    with pytest.raises(ValidationError, match="núcleo es de nivel"):
        Caso.model_validate(_caso(categoria="ley+reglamento"))


def test_por_numero_no_exige_nivel() -> None:
    Caso.model_validate(_caso(categoria="por_numero"))


def test_evidencia_de_articulo_no_esperado() -> None:
    with pytest.raises(ValidationError, match="no esperados"):
        Caso.model_validate(_caso(evidencia=[{"articulo": "LIVA 2-A", "cita": "la tasa del 16%"}]))


def test_nucleo_y_aceptables_no_se_traslapan() -> None:
    with pytest.raises(ValidationError, match="núcleo y aceptable"):
        Caso.model_validate(_caso(articulos={"nucleo": ["LIVA 1"], "aceptables": ["LIVA 1"]}))


def test_campos_desconocidos_se_rechazan() -> None:
    with pytest.raises(ValidationError):
        Caso.model_validate(_caso(articulos_esperados=["LIVA 1"]))


def test_ids_repetidos(tmp_path: Path) -> None:
    ruta = tmp_path / "golden.yaml"
    ruta.write_text(
        "- {id: G01, pregunta: '¿Cuál es la tasa del IVA?', categoria: ley, estilo: precisa,"
        " articulos: {nucleo: [LIVA 1]}, respuesta: {tipo: dato, valores: [{valor: 16}]},"
        " evidencia: [{articulo: LIVA 1, cita: 'la tasa del 16%'}]}\n" * 2,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ids repetidos"):
        cargar_golden(ruta)


def test_el_golden_set_carga() -> None:
    casos = cargar_golden()
    assert len(casos) == 15
    assert [c.id for c in casos] == [f"G{i:02d}" for i in range(1, 16)]


# --- Contra el corpus (se salta sin los PDFs) ---------------------------------------


def _normalizar(texto: str) -> str:
    return re.sub(r"\s+", " ", texto).strip()


@pytest.fixture(scope="module")
def corpus() -> dict[str, Articulo]:
    if faltan := [c for c, ruta in ARCHIVOS.items() if not ruta.exists()]:
        pytest.skip(f"faltan PDFs: {faltan}")
    imagenes = cargar_imagenes(IMAGENES)
    return {
        f"{clave} {a.id}": a
        for clave, ruta in ARCHIVOS.items()
        for a in procesar(clave, ruta, imagenes, maximo=1000).articulos
    }


@pytest.mark.parametrize("caso", cargar_golden(), ids=lambda c: c.id)
def test_articulos_existen_y_estan_vigentes(caso: Caso, corpus: dict[str, Articulo]) -> None:
    for referencia in caso.articulos.todos:
        assert referencia in corpus, f"{caso.id}: {referencia} no existe en el corpus"
        assert not corpus[referencia].derogado, f"{caso.id}: {referencia} está derogado"


@pytest.mark.parametrize("caso", cargar_golden(), ids=lambda c: c.id)
def test_citas_aparecen_en_su_articulo(caso: Caso, corpus: dict[str, Articulo]) -> None:
    for evidencia in caso.evidencia:
        texto = _normalizar(corpus[evidencia.articulo].texto)
        assert _normalizar(evidencia.cita) in texto, (
            f"{caso.id}: la cita no aparece en {evidencia.articulo}: {evidencia.cita!r}"
        )
