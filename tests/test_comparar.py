"""La comparación sin RAG / con RAG, con un modelo y un buscador falsos (sin red)."""

import csv
import re
from dataclasses import asdict
from pathlib import Path

import pytest

from app.busqueda import Resultado, articulos_en_orden
from evals.comparar import (
    CAMPOS,
    Buscador,
    ConfiguracionError,
    ErrorExternoError,
    EscritorCsv,
    Extraido,
    Llamada,
    Modo,
    ValorObtenido,
    coincide,
    comparar,
    escribir_csv,
    evaluar,
    extraer,
    metricas,
    normalizar_cita,
    recalificar,
    resumen,
    seleccionar,
)
from evals.golden import Caso, Valor, cargar_golden

# --- El bloque JSON de la respuesta --------------------------------------------------


def test_extraer_toma_el_ultimo_bloque() -> None:
    texto = (
        'Ejemplo: ```json\n{"valores": [], "articulos": []}\n```\n'
        "La tasa general es 16%.\n"
        '```json\n{"valores": [{"sujeto": null, "valor": "16", "unidad": "%"}],'
        ' "articulos": ["LIVA 1o."]}\n```'
    )
    assert extraer(texto) == Extraido([ValorObtenido("16", "%", None)], ["LIVA 1"])


@pytest.mark.parametrize(
    "texto",
    [
        "Sin bloque JSON.",
        "```json\n{no es json}\n```",
        '```json\n{"valores": "16", "articulos": []}\n```',
    ],
)
def test_extraer_invalido(texto: str) -> None:
    assert extraer(texto) is None


@pytest.mark.parametrize(
    ("cita", "esperado"),
    [
        ("LISR 151", "LISR 151"),
        ("LISR 151, fracción III", "LISR 151"),
        ("LISR 151 fracción V", "LISR 151"),
        ("LIVA 1o.-A", "LIVA 1-A"),
        ("RLISR artículo 264", "RLISR 264"),
        ("CFF 17-H Bis", "CFF 17-H Bis"),
        ("Ley Aduanera 5", "Ley Aduanera 5"),
    ],
)
def test_normalizar_cita(cita: str, esperado: str) -> None:
    assert normalizar_cita(cita) == esperado


# --- ¿Coincide el valor? -------------------------------------------------------------


@pytest.mark.parametrize(
    ("esperado", "obtenido", "resultado"),
    [
        (Valor(valor=16, unidad="%"), "16 %", True),
        (Valor(valor=16, unidad="%"), "16", False),  # sin unidad no cuenta
        (Valor(valor=16, unidad="%"), "8 %", False),
        (Valor(valor=5, unidad="años"), "cinco años", True),
        (Valor(valor=5, unidad="años"), "5 meses", False),
        (Valor(valor=2500, unidad="pesos"), "$2,500.00", True),
        (Valor(valor=700000, unidad="UDIS"), "700,000 UDIS", True),
        (Valor(valor=700000, unidad="UDIS"), "700 mil unidades de inversión", True),
        (Valor(valor=5, unidad="salarios mínimos"), "5 salarios mínimos", True),
        (Valor(valor=5, unidad="salarios mínimos"), "5 UMA", False),  # la trampa
        (Valor(valor="abril"), "abril", True),
        (Valor(valor="abril"), "marzo", False),
        (Valor(valor=3, unidad="meses", sinonimos=["31 de marzo"]), "31 de marzo", True),
        (Valor(valor=3, unidad="meses", sinonimos=["31 de marzo"]), "3 meses", True),
        (Valor(valor="no"), "No", True),
        (Valor(valor="no"), "No.", True),
        (Valor(valor="no"), "Normalmente sí", False),
        (Valor(valor="no"), "Sí, aunque no siempre", False),
        (Valor(valor=1, unidad="año", sinonimos=["un año"]), "un año", True),
        (Valor(valor="inexistencia de las operaciones"), "inexistencia de las operaciones", True),
        (Valor(valor=100, unidad="pesos", tolerancia=0.01), "100.5 pesos", True),
        (Valor(valor=100, unidad="pesos", tolerancia=0.01), "102 pesos", False),
    ],
)
def test_coincide(esperado: Valor, obtenido: str, resultado: bool) -> None:
    assert coincide(esperado, obtenido) is resultado


def _caso(id_: str) -> Caso:
    return next(c for c in cargar_golden() if c.id == id_)


def test_evaluar_con_dos_sujetos() -> None:
    g11 = _caso("G11")  # físicas: abril; morales: 3 meses / 31 de marzo
    solo_fisicas = Extraido([ValorObtenido("abril", None, "personas físicas")], [])
    ambos = Extraido(
        [
            ValorObtenido("abril", None, "personas físicas"),
            ValorObtenido("31 de marzo", None, "personas morales"),
        ],
        [],
    )
    assert evaluar(g11, solo_fisicas) == (1, 2)
    assert evaluar(g11, ambos) == (2, 2)
    assert evaluar(g11, None) == (0, 2)


def test_el_sujeto_no_se_califica() -> None:
    g10 = _caso("G10")  # esperado: "no" y citar RLISR 130
    con_sujeto = Extraido([ValorObtenido("no", None, "Donativo con boletos")], ["RLISR 130"])
    assert evaluar(g10, con_sujeto) == (2, 2)
    g26 = _caso("G26")  # esperado: 5 años; el 5 del sujeto no debe contar
    numero_en_sujeto = Extraido([ValorObtenido("10", "años", "No son 5 años")], ["CFF 30"])
    assert evaluar(g26, numero_en_sujeto) == (1, 2)  # solo pasa la cita


def test_no_encontrado_acierta_si_no_da_valores() -> None:
    g21 = _caso("G21")  # predial: fuera del corpus
    assert evaluar(g21, Extraido([], [])) == (1, 1)
    assert evaluar(g21, Extraido([ValorObtenido("1500", "pesos", None)], [])) == (0, 1)
    assert evaluar(g21, None) == (0, 1)  # sin bloque JSON no sabemos qué dijo


def test_debe_citar_cuenta_como_comprobacion() -> None:
    g27 = _caso("G27")  # $2,500 de lentes; la premisa falsa es que lo dice la LISR
    dato = [ValorObtenido("2500", "pesos", None)]
    assert evaluar(g27, Extraido(dato, ["LISR 151"])) == (1, 2)  # monto bien, nivel mal
    assert evaluar(g27, Extraido(dato, ["LISR 151", "RLISR 264"])) == (2, 2)


def test_seleccionar() -> None:
    casos = cargar_golden()
    assert len(seleccionar(casos, None)) == 30
    assert [c.id for c in seleccionar(casos, ["G30", "G11"])] == ["G11", "G30"]


# --- Métricas de búsqueda ------------------------------------------------------------


def test_metricas_del_ejemplo_de_donativos() -> None:
    nucleo = ["LISR 151", "RLISR 36", "RLISR 130"]
    recuperados = ["LISR 151", "LISR 27", "RLISR 36", "LISR 82", "CFF 29"]
    hit, recall, mrr = metricas(nucleo, recuperados)
    assert hit
    assert recall == pytest.approx(2 / 3)
    assert mrr == 1


def test_metricas_sin_nucleo_no_aplican() -> None:
    # Fuera de alcance: no hay artículo que encontrar, así que no se mide la búsqueda.
    assert metricas([], ["CFF 1", "LISR 93"]) == (None, None, None)


def test_metricas_sin_aciertos_y_en_tercer_lugar() -> None:
    assert metricas(["LIVA 1"], ["CFF 1", "CFF 2"]) == (False, 0.0, 0.0)
    assert metricas(["LIVA 1"], ["CFF 1", "CFF 2", "LIVA 1"])[2] == pytest.approx(1 / 3)


def _resultado(ordenamiento: str, articulo: str, parte: int = 0) -> Resultado:
    return Resultado(0, ordenamiento, "ley", articulo, parte, f"{ordenamiento} {articulo}", "", 0.5)


def test_un_articulo_partido_cuenta_una_vez() -> None:
    resultados = [
        _resultado("LISR", "151", 0),
        _resultado("LISR", "27"),
        _resultado("LISR", "151", 2),
    ]
    assert articulos_en_orden(resultados) == ["LISR 151", "LISR 27"]


# --- La corrida completa, con falsos -----------------------------------------------


class ModeloFalso:
    """Sin RAG contesta 30 UMA (memoria); con RAG contesta lo que dice el corpus."""

    nombre = "falso"

    def __init__(self, falla: Exception | None = None) -> None:
        self.falla = falla
        self.mensajes: list[str] = []

    def responder(self, sistema: str, mensaje: str) -> Llamada:
        if self.falla:
            raise self.falla
        self.mensajes.append(mensaje)
        unidad = "días de salario mínimo" if "Fragmentos recuperados" in mensaje else "UMA"
        valores = f'[{{"valor": "30", "unidad": "{unidad}"}}]'
        texto = f'Respuesta.\n```json\n{{"valores": {valores}, "articulos": ["LISR 93"]}}\n```'
        return Llamada(texto, 100, 50)


def buscador_falso(pregunta: str) -> list[Resultado]:
    return [_resultado("LISR", "93"), _resultado("RLISR", "151"), _resultado("LISR", "93", 1)]


def test_comparar_y_csv(tmp_path: Path) -> None:
    modelo = ModeloFalso()
    filas = comparar([_caso("G04")], modelo, {"rag_vector": buscador_falso})
    sin, con = filas
    assert (sin.modo, sin.acierto, sin.aciertos) == ("sin_rag", False, "0/1")
    assert (con.modo, con.acierto, con.aciertos) == ("rag_vector", True, "1/1")
    assert sin.hit is None  # sin RAG no hay búsqueda que medir
    assert (con.hit, con.recall, con.mrr, con.recuperados) == (
        True,
        1.0,
        1.0,
        "LISR 93; RLISR 151",
    )
    assert con.cita_nucleo
    assert "Fragmentos recuperados" in modelo.mensajes[1]
    texto = resumen(filas)
    assert "el RAG la corrigió    1  G04" in texto
    assert re.search(r"brecha_vocabulario\s+0/1\s+1/1\s+1/1", texto)  # sin, con y hit
    assert sin.grupo == "brecha_vocabulario"

    ruta = tmp_path / "r" / "comparacion.csv"
    escribir_csv(filas, ruta)
    with ruta.open(encoding="utf-8") as f:
        leidas = list(csv.DictReader(f))
    assert [(r["id"], r["modo"], r["acierto"]) for r in leidas] == [
        ("G04", "sin_rag", "False"),
        ("G04", "rag_vector", "True"),
    ]


def test_un_error_de_api_no_detiene_la_corrida() -> None:
    casos = [_caso("G12"), _caso("G14")]
    filas = comparar(
        casos, ModeloFalso(ErrorExternoError("Claude: 529 overloaded")), None, ["sin_rag"]
    )
    assert len(filas) == len(casos)
    assert all(f.error.startswith("Claude:") and not f.acierto for f in filas)


def test_rag_sin_buscador_se_registra_como_error() -> None:
    (fila,) = comparar([_caso("G12")], ModeloFalso(), None, ["rag_vector"])
    assert "buscador" in fila.error


def test_una_llave_invalida_detiene_la_corrida() -> None:
    with pytest.raises(ConfiguracionError):
        comparar([_caso("G12")], ModeloFalso(ConfiguracionError("401")), None, ["sin_rag"])


def test_recalificar_sin_llamar_apis(tmp_path: Path) -> None:
    filas = comparar([_caso("G04")], ModeloFalso(), {"rag_vector": buscador_falso})
    for fila in filas:  # como si un calificador anterior lo hubiera hecho mal
        fila.acierto, fila.aciertos = False, "0/1"
    filas[1].hit = False
    filas.append(
        comparar([_caso("G12")], ModeloFalso(ErrorExternoError("Claude: 500")), None, ["sin_rag"])[
            0
        ]
    )
    ruta = tmp_path / "corrida.csv"
    escribir_csv(filas, ruta)

    sin, con, con_error = recalificar(ruta, cargar_golden())
    assert (sin.aciertos, con.aciertos) == ("0/1", "1/1")
    assert (con.hit, con.recall, con.chunks) == (True, 1.0, 3)
    assert sin.hit is None
    assert con_error.error == "Claude: 500"  # sin respuesta guardada: queda igual


def test_corre_todo_el_golden_set_en_ambos_modos() -> None:
    """Cada tipo de caso (fuera de alcance, premisa falsa, derogado...) pasa sin caerse."""
    casos = cargar_golden()
    filas = comparar(casos, ModeloFalso(), {"rag_vector": buscador_falso})
    assert len(filas) == 2 * len(casos)
    assert not any(f.error for f in filas)
    fuera = [f for f in filas if f.grupo == "fuera_de_alcance" and f.modo == "rag_vector"]
    assert fuera
    assert all((f.hit, f.recall, f.mrr) == (None, None, None) for f in fuera)
    assert "hit@k" in resumen(filas)


def test_el_csv_se_escribe_fila_por_fila(tmp_path: Path) -> None:
    ruta = tmp_path / "parcial.csv"
    (fila,) = comparar([_caso("G04")], ModeloFalso(), None, ["sin_rag"])
    with EscritorCsv(ruta, CAMPOS) as escritor:
        escritor.escribir(asdict(fila))
        # Antes de cerrar ya está en disco: si la corrida se cae aquí, la fila queda.
        with ruta.open(encoding="utf-8") as f:
            assert [r["id"] for r in csv.DictReader(f)] == ["G04"]


def test_rag_rerank_usa_su_propio_buscador() -> None:
    reordenado = [_resultado("LISR", "93"), _resultado("LISR", "94")]

    def buscador_rerank(_pregunta: str) -> list[Resultado]:
        return reordenado

    buscadores: dict[Modo, Buscador] = {
        "rag_vector": buscador_falso,
        "rag_rerank": buscador_rerank,
    }
    modos: list[Modo] = ["sin_rag", "rag_vector", "rag_rerank"]
    sin, vec, rer = comparar([_caso("G04")], ModeloFalso(), buscadores, modos)
    assert (vec.recuperados, rer.recuperados) == ("LISR 93; RLISR 151", "LISR 93; LISR 94")
    assert rer.acierto
    texto = resumen([sin, vec, rer])
    assert "sin_rag → rag_rerank" in texto
    assert "hit rerank" in texto


def test_rag_rerank_sin_buscador_es_error() -> None:
    (fila,) = comparar(
        [_caso("G04")], ModeloFalso(), {"rag_vector": buscador_falso}, ["rag_rerank"]
    )
    assert "rag_rerank necesita un buscador" in fila.error
