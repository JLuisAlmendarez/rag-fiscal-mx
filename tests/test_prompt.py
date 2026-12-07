"""El prompt del sistema: lo que debe cumplir para que funcionen la caché y las evals."""

import re

from app.agente.prompt import DISCLAIMER, SISTEMA
from app.tools.buscar import HERRAMIENTA as BUSCAR
from app.tools.normas import BUSCAR_ARTICULO, LEY_DE, REGLAMENTACION_DE


def test_pide_el_disclaimer_literal() -> None:
    # La evaluación del disclaimer es determinista: busca esta línea exacta.
    assert SISTEMA.rstrip().endswith(DISCLAIMER)


def test_nombra_las_herramientas_que_existen() -> None:
    # Si se renombra una herramienta, el prompt tiene que cambiar con ella.
    for h in (BUSCAR, BUSCAR_ARTICULO, REGLAMENTACION_DE, LEY_DE):
        assert f"`{h.nombre}`" in SISTEMA


def test_nada_variable() -> None:
    # El sistema es el prefijo de la caché: una fecha lo cambiaría en cada corrida.
    assert not re.search(r"\d{4}-\d{2}-\d{2}", SISTEMA)


def test_alcanza_para_la_cache() -> None:
    # Haiku 5.5 solo guarda en caché prefijos de 512 tokens o más; con ~3.5 caracteres por
    # token en español, el sistema solo debería bastar.
    assert len(SISTEMA) / 3.5 > 512


def test_trato_de_usted() -> None:
    assert "de usted" in SISTEMA


def test_no_supone_persona_fisica() -> None:
    # G11 y G15: el agente contestaba solo para persona física porque el prompt lo decía.
    assert "a personas físicas" not in SISTEMA
    assert "No supongas que es persona física" in SISTEMA


def test_pide_el_numero_con_su_articulo() -> None:
    # G13: decía "la tasa general" sin el 16% ni LIVA 1.
    assert 'No digas "la tasa general"' in SISTEMA
