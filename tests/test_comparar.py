"""La comparación sin RAG / rag_rerank / agente, con LLM, buscador y agente falsos (sin red)."""

import asyncio
import csv
import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import pytest
import voyageai.error

from app.agente.fabrica import articulos_leidos as leidos
from app.agente.grafo import Estado
from app.agente.prompt import DISCLAIMER
from app.agente.prompt import SISTEMA as SISTEMA_PRODUCCION
from app.busqueda import Resultado, articulos_en_orden
from app.llm import (
    ConfiguracionLLMError,
    ExternoLLMError,
    LlamadaHerramienta,
    Mensaje,
    Respuesta,
    ResultadoHerramienta,
    Texto,
    Uso,
)
from evals.comparar import (
    CAMPOS,
    INSTRUCCION_RAG,
    SISTEMA,
    SISTEMA_AGENTE,
    Agente,
    ConfiguracionError,
    EscritorCsv,
    Extraido,
    Fila,
    Modo,
    Recursos,
    TopeCorridaError,
    ValorObtenido,
    coincide,
    comparar,
    criterios,
    escribir_csv,
    evaluar,
    extraer,
    metricas,
    normalizar_cita,
    recalificar,
    resumen,
    seleccionar,
    tabla_criterios,
)
from evals.golden import Caso, Valor, cargar_golden
from evals.juez import JuezClaude
from tests.test_juez import LLMJuezFalso, _datos  # pyright: ignore[reportPrivateUsage]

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
        ("RMF 2.7.1.21.", "RMF 2.7.1.21"),
        ("RMF regla 2.7.1.35, fracción I", "RMF 2.7.1.35"),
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
        (Valor(valor=30, unidad="días de salario mínimo"), "30 días de UMA", False),  # G04
        (
            Valor(valor=30, unidad="días de salario mínimo"),
            "30 días de salario mínimo general",
            True,
        ),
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
    assert len(seleccionar(casos, None)) == 35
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

COSTO = 0.001  # lo que cuesta cada respuesta falsa del LLM


def _json(unidad: str, articulos: str = '"LISR 93"') -> str:
    valores = f'[{{"valor": "30", "unidad": "{unidad}"}}]'
    return f'```json\n{{"valores": {valores}, "articulos": [{articulos}]}}\n```'


def _respuesta(texto: str, costo: float = COSTO) -> Respuesta:
    return Respuesta(
        Mensaje("asistente", (Texto(texto),)), "fin", Uso(100, 0, 0, 50), costo, "falso"
    )


class LLMFalso:
    """Sin RAG contesta 30 UMA (memoria); con RAG contesta lo que dice el corpus."""

    def __init__(self, falla: Exception | None = None) -> None:
        self.falla = falla
        self.mensajes: list[str] = []

    async def chat(self, *, sistema: str, mensajes: Sequence[Mensaje]) -> Respuesta:
        if self.falla:
            raise self.falla
        (texto,) = (b.texto for b in mensajes[-1].bloques if isinstance(b, Texto))
        self.mensajes.append(texto)
        unidad = "días de salario mínimo" if "Fragmentos recuperados" in texto else "UMA"
        return _respuesta(f"Respuesta.\n{_json(unidad)}")


def buscador_falso(pregunta: str) -> list[Resultado]:
    return [_resultado("LISR", "93"), _resultado("RLISR", "151"), _resultado("LISR", "93", 1)]


def agente_falso(falla: Exception | None = None) -> Agente:
    """Busca, le falla una herramienta, lee LISR 93 y contesta con el bloque JSON."""

    async def agente(pregunta: str) -> Estado:
        if falla:
            raise falla
        pedidas = (
            LlamadaHerramienta("1", "buscar", {"consulta": pregunta}),
            LlamadaHerramienta("2", "buscar_articulo", {"ordenamiento": "LISR"}),
        )
        resultados = Mensaje.resultados(
            [
                ResultadoHerramienta("1", "[LISR 93] (ley) Artículo 93\n…\n\n---\n\n[CFF 1] (ley)"),
                ResultadoHerramienta("2", "[RLISR 9] (reglamento) no debería contar", True),
            ]
        )
        final = f"Respuesta.\n{DISCLAIMER}\n{_json('días de salario mínimo')}"
        return {
            "mensajes": [
                Mensaje.usuario(pregunta),
                Mensaje("asistente", pedidas),
                resultados,
                Mensaje("asistente", (Texto(final),)),
            ],
            "llamadas": 2,
            "costo_usd": 0.004,
            "uso": Uso(3000, 1000, 2000, 200),
            "cierre": None,
        }

    return agente


def correr(
    casos: Sequence[Caso],
    recursos: Recursos,
    modos: Sequence[Modo] = ("sin_rag", "rag_rerank"),
    tope_usd: float | None = None,
) -> list[Fila]:
    return asyncio.run(comparar(casos, recursos, modos=modos, tope_usd=tope_usd))


def test_comparar_y_csv(tmp_path: Path) -> None:
    llm = LLMFalso()
    filas = correr([_caso("G04")], Recursos(llm, "falso", buscar=buscador_falso))
    sin, con = filas
    assert (sin.modo, sin.acierto, sin.aciertos) == ("sin_rag", False, "0/1")
    assert (con.modo, con.acierto, con.aciertos) == ("rag_rerank", True, "1/1")
    assert sin.hit is None  # sin RAG no hay búsqueda que medir
    assert (con.hit, con.recall, con.mrr, con.recuperados) == (
        True,
        1.0,
        1.0,
        "LISR 93; RLISR 151",
    )
    assert con.cita_nucleo
    assert (con.costo_usd, con.tokens_entrada, con.tokens_salida) == (COSTO, 100, 50)
    assert "Fragmentos recuperados" in llm.mensajes[1]
    texto = resumen(filas)
    assert re.search(r"rag_rerank la corrigió\s+1  G04", texto)
    assert re.search(r"brecha_vocabulario\s+0/1\s+1/1\s+1/1", texto)  # sin, con y hit
    assert "Gasto de la corrida: 0.0020 USD" in texto
    assert sin.grupo == "brecha_vocabulario"

    ruta = tmp_path / "r" / "comparacion.csv"
    escribir_csv(filas, ruta)
    with ruta.open(encoding="utf-8") as f:
        leidas = list(csv.DictReader(f))
    assert [(r["id"], r["modo"], r["acierto"], r["costo_usd"]) for r in leidas] == [
        ("G04", "sin_rag", "False", "0.001"),
        ("G04", "rag_rerank", "True", "0.001"),
    ]


def test_modo_agente() -> None:
    recursos = Recursos(LLMFalso(), "falso", buscar=buscador_falso, agente=agente_falso())
    rer, age = correr([_caso("G04")], recursos, ["rag_rerank", "agente"])
    assert (age.modo, age.acierto, age.cita_nucleo, age.error) == ("agente", True, True, "")
    # Lo que leyó: sin repetir, en orden, y sin la herramienta que falló.
    assert age.recuperados == "LISR 93; CFF 1"
    assert (age.hit, age.mrr, age.chunks) == (True, 1.0, None)
    assert (age.llamadas, age.cierre, age.costo_usd) == (2, "", 0.004)
    assert (age.tokens_entrada, age.tokens_salida) == (6000, 200)  # todo el prompt
    texto = resumen([rer, age])
    assert "rag_rerank → agente" in texto
    assert re.search(r"acierta en los dos\s+1  G04", texto)
    assert "2.0 llamadas/pregunta   cierres 0" in texto
    assert "hit agente" in texto


def test_leidos_sin_errores_ni_repetidos() -> None:
    mensajes = [
        Mensaje.resultados(
            [
                ResultadoHerramienta("1", "[LISR 27] (ley) x\n\n---\n\n[LISR 93] (ley) y"),
                ResultadoHerramienta("2", "[CFF 1] (ley) no cuenta", es_error=True),
            ]
        ),
        Mensaje.resultados([ResultadoHerramienta("3", "[LISR 93] (ley) DEROGADO\nz")]),
    ]
    assert leidos(mensajes) == ["LISR 27", "LISR 93"]


def test_el_prompt_del_agente_es_el_de_produccion_mas_el_formato() -> None:
    assert SISTEMA_AGENTE.startswith(SISTEMA_PRODUCCION)
    assert "Después de la línea del aviso, agrega SIEMPRE un bloque ```json" in SISTEMA_AGENTE
    assert 'deja "valores" vacío, aunque en el texto' in SISTEMA_AGENTE
    assert 'pon "exento" en valor' in SISTEMA_AGENTE
    assert 'nunca solo dentro de "sujeto"' in SISTEMA_AGENTE  # G01


def test_un_error_de_api_no_detiene_la_corrida() -> None:
    casos = [_caso("G12"), _caso("G14")]
    recursos = Recursos(
        LLMFalso(ExternoLLMError("529 overloaded")),
        "falso",
        agente=agente_falso(ExternoLLMError("500")),
    )
    filas = correr(casos, recursos, ["sin_rag", "agente"])
    assert len(filas) == 2 * len(casos)
    assert all(f.error.startswith("Claude:") and not f.acierto for f in filas)


def test_sin_buscador_o_sin_agente_se_registra_como_error() -> None:
    rer, age = correr([_caso("G12")], Recursos(LLMFalso(), "falso"), ["rag_rerank", "agente"])
    assert "rag_rerank necesita un buscador" in rer.error
    assert "agente necesita" in age.error


@pytest.mark.parametrize(
    "recursos",
    [
        Recursos(LLMFalso(ConfiguracionLLMError("401")), "falso"),
        Recursos(LLMFalso(), "falso", agente=agente_falso(ConfiguracionLLMError("402"))),
        Recursos(
            LLMFalso(),
            "falso",
            agente=agente_falso(voyageai.error.AuthenticationError("llave inválida")),
        ),
    ],
)
def test_una_llave_invalida_detiene_la_corrida(recursos: Recursos) -> None:
    modos: list[Modo] = ["agente"] if recursos.agente else ["sin_rag"]
    with pytest.raises(ConfiguracionError):
        correr([_caso("G12")], recursos, modos)


def test_el_tope_detiene_la_corrida_antes_del_siguiente_caso() -> None:
    casos = [_caso("G04"), _caso("G12"), _caso("G14")]
    recursos = Recursos(LLMFalso(), "falso", buscar=buscador_falso)
    with pytest.raises(TopeCorridaError) as e:
        correr(casos, recursos, tope_usd=2.5 * COSTO)
    # Corre mientras lo gastado no llega al tope: 0, 1 y 2 milésimas; con 3 se detiene.
    assert [(f.id, f.modo) for f in e.value.filas] == [
        ("G04", "sin_rag"),
        ("G04", "rag_rerank"),
        ("G12", "sin_rag"),
    ]
    assert str(e.value) == "se gastaron 0.0030 USD; el tope de la corrida es 0.0025"
    assert len(correr(casos, recursos, tope_usd=1.0)) == 6


def test_recalificar_sin_llamar_apis(tmp_path: Path) -> None:
    recursos = Recursos(LLMFalso(), "falso", buscar=buscador_falso, agente=agente_falso())
    filas = correr([_caso("G04")], recursos, ["sin_rag", "rag_rerank", "agente"])
    for fila in filas:  # como si un calificador anterior lo hubiera hecho mal
        fila.acierto, fila.aciertos = False, "0/1"
    filas[1].hit = False
    con_falla = Recursos(LLMFalso(ExternoLLMError("500")), "falso")
    filas += correr([_caso("G12")], con_falla, ["sin_rag"])
    ruta = tmp_path / "corrida.csv"
    escribir_csv(filas, ruta)

    sin, con, age, con_error = recalificar(ruta, cargar_golden())
    assert (sin.aciertos, con.aciertos, age.aciertos) == ("0/1", "1/1", "1/1")
    assert (con.hit, con.recall, con.chunks, con.costo_usd) == (True, 1.0, 3, COSTO)
    assert (age.llamadas, age.recuperados, age.hit) == (2, "LISR 93; CFF 1", True)
    assert sin.hit is None
    assert con_error.error == "Claude: 500"  # sin respuesta guardada: queda igual


def test_recalificar_un_csv_de_la_fase_2(tmp_path: Path) -> None:
    """Los CSVs viejos no traen llamadas, cierre ni costo: quedan en su valor neutro."""
    ruta = tmp_path / "viejo.csv"
    viejos = ["id", "modo", "chunks", "recuperados", "tokens_entrada", "respuesta"]
    with ruta.open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=viejos)
        escritor.writeheader()
        escritor.writerow(
            {
                "id": "G04",
                "modo": "rag_vector",
                "chunks": "5",
                "recuperados": "LISR 93",
                "tokens_entrada": "900",
                "respuesta": _json("días de salario mínimo"),
            }
        )
    (fila,) = recalificar(ruta, cargar_golden())
    assert (fila.acierto, fila.chunks, fila.tokens_entrada) == (True, 5, 900)
    assert (fila.costo_usd, fila.llamadas, fila.cierre, fila.latencia_s) == (0.0, None, "", 0.0)
    assert "rag_vector" in resumen([fila])  # el modo volvió (0039): se resume


def test_corre_todo_el_golden_set_en_los_tres_modos() -> None:
    """Cada tipo de caso (fuera de alcance, premisa falsa, derogado...) pasa sin caerse."""
    casos = cargar_golden()
    recursos = Recursos(LLMFalso(), "falso", buscar=buscador_falso, agente=agente_falso())
    filas = correr(casos, recursos, ["sin_rag", "rag_rerank", "agente"])
    assert len(filas) == 3 * len(casos)
    assert not any(f.error for f in filas)
    fuera = [f for f in filas if f.grupo == "fuera_de_alcance" and f.modo != "sin_rag"]
    assert fuera
    assert all((f.hit, f.recall, f.mrr) == (None, None, None) for f in fuera)
    texto = resumen(filas)
    assert all(f"{a} → {b}" in texto for a, b in [("sin_rag", "rag_rerank"), ("sin_rag", "agente")])


def test_el_csv_se_escribe_fila_por_fila(tmp_path: Path) -> None:
    ruta = tmp_path / "parcial.csv"
    (fila,) = correr([_caso("G04")], Recursos(LLMFalso(), "falso"), ["sin_rag"])
    with EscritorCsv(ruta, CAMPOS) as escritor:
        escritor.escribir(asdict(fila))
        # Antes de cerrar ya está en disco: si la corrida se cae aquí, la fila queda.
        with ruta.open(encoding="utf-8") as f:
            assert [r["id"] for r in csv.DictReader(f)] == ["G04"]


def test_los_prompts_no_soplan_respuestas_del_golden_set() -> None:
    """Un ejemplo del prompt que coincide con una respuesta esperada se la da al modelo."""
    casos = cargar_golden()
    montos = {
        f"{v.valor:g}"
        for c in casos
        for v in c.respuesta.valores
        if not isinstance(v.valor, str) and v.valor >= 100  # los chicos (5, 16) son comunes
    }
    articulos = {
        a
        for c in casos
        for a in (*c.articulos.nucleo, *c.articulos.aceptables, *c.respuesta.debe_citar)
    }
    for prompt in (SISTEMA + INSTRUCCION_RAG, SISTEMA_AGENTE):
        sin_miles = prompt.replace(",", "")
        assert not [m for m in montos if re.search(rf"(?<![\d.]){m}(?![\d.])", sin_miles)]
        assert not [a for a in articulos if re.search(rf"{re.escape(a)}(?![\w-])", prompt)]


# --- rag_vector y el juez -----------------------------------------------------------


def buscador_vector_falso(pregunta: str) -> list[Resultado]:
    return [_resultado("RLISR", "151"), _resultado("LISR", "93")]


def test_rag_vector_usa_su_propio_buscador() -> None:
    recursos = Recursos(
        LLMFalso(), "falso", buscar=buscador_falso, buscar_vector=buscador_vector_falso
    )
    vec, rer = correr([_caso("G04")], recursos, ["rag_vector", "rag_rerank"])
    assert vec.recuperados == "RLISR 151; LISR 93"
    assert vec.mrr == 0.5  # LISR 93 llegó segundo
    assert rer.recuperados == "LISR 93; RLISR 151"
    assert "rag_vector → rag_rerank" in resumen([vec, rer])


def test_con_juez_cada_modo_se_califica_con_lo_que_leyo() -> None:
    llm_juez = LLMJuezFalso(_datos("yes"))
    recursos = Recursos(
        LLMFalso(),
        "falso",
        buscar=buscador_falso,
        agente=agente_falso(),
        buscar_vector=buscador_vector_falso,
        juez=JuezClaude(llm_juez),
    )
    modos: list[Modo] = ["sin_rag", "rag_vector", "rag_rerank", "agente"]
    filas = correr([_caso("G04"), _caso("G21")], recursos, modos)
    g04 = {f.modo: f for f in filas if f.id == "G04"}
    g21 = [f for f in filas if f.id == "G21"]

    assert g04["sin_rag"].faithfulness is None  # sin contexto no hay contra qué medir
    assert g04["sin_rag"].relevancia == pytest.approx(1.0)
    for modo in ("rag_vector", "rag_rerank", "agente"):
        assert g04[modo].faithfulness == pytest.approx(1.0), modo
        assert g04[modo].costo_juez_usd > 0
        assert g04[modo].juez_error == ""
    # Fuera de alcance no se juzga.
    assert all(f.faithfulness is None and f.costo_juez_usd == 0 for f in g21)
    # El contexto del juez es lo que leyó cada modo, y no le llega el bloque JSON.
    assert any("Artículo 93" in p for p in llm_juez.prompts)
    assert not any("```json" in p for p in llm_juez.prompts)

    texto = resumen(filas)
    assert "faithfulness" in texto
    assert "agente       1.00 ( 1/ 1)" in texto
    total = sum(f.costo_usd + f.costo_juez_usd for f in filas)
    assert f"Gasto de la corrida: {total:.4f} USD" in texto


def test_el_tope_cuenta_lo_que_gasta_el_juez() -> None:
    recursos = Recursos(
        LLMFalso(), "falso", buscar=buscador_falso, juez=JuezClaude(LLMJuezFalso(_datos("yes")))
    )
    casos = [_caso("G04"), _caso("G12"), _caso("G14")]
    with pytest.raises(TopeCorridaError) as e:
        correr(casos, recursos, ["rag_rerank"], tope_usd=0.005)
    assert len(e.value.filas) < len(casos)  # sin juez, 0.005 alcanzaba para los tres


def test_recalificar_conserva_lo_del_juez(tmp_path: Path) -> None:
    recursos = Recursos(
        LLMFalso(), "falso", buscar=buscador_falso, juez=JuezClaude(LLMJuezFalso(_datos("no")))
    )
    filas = correr([_caso("G04")], recursos, ["rag_rerank"])
    ruta = tmp_path / "con_juez.csv"
    escribir_csv(filas, ruta)
    (fila,) = recalificar(ruta, cargar_golden())
    assert fila.faithfulness == pytest.approx(0.0)
    assert fila.costo_juez_usd == filas[0].costo_juez_usd
    assert "Faithfulness bajo" in resumen([fila])


# --- Criterios de éxito ---------------------------------------------------------------


def test_criterios_de_exito_con_lo_que_hay_en_las_filas() -> None:
    casos = [_caso("G04"), _caso("G21"), _caso("G26"), _caso("G27")]
    recursos = Recursos(LLMFalso(), "falso", agente=agente_falso())
    filas = correr(casos, recursos, ["agente"])
    assert filas[0].herramientas == "buscar; buscar_articulo"
    for fila, segundos in zip(filas, (5.0, 6.0, 8.0, 25.0), strict=True):
        fila.latencia_s = segundos  # los falsos tardan 0 s

    por_nombre = {c.nombre.split(" (")[0]: c for c in criterios(filas, cargar_golden())}
    # El agente falso contesta 30 días a todo: G21 (fuera de alcance) da valores y falla.
    assert por_nombre["Fuera de alcance"].pasa is False
    assert por_nombre["Fuera de alcance"].no_negociable
    assert por_nombre["Disclaimer presente"].pasa is True
    assert por_nombre["Llamadas a herramientas"].valor == "2.0"
    assert por_nombre["Faithfulness"].pasa is None  # sin --juez no se mide
    assert por_nombre["Herramientas esperadas usadas"].pasa is not None
    assert por_nombre["Latencia p95"].pasa is False  # 25 s pesa en el p95

    tabla = tabla_criterios(criterios(filas, cargar_golden()))
    assert "Fuera de alcance *" in tabla
    assert "NO PASA" in tabla


def test_jerarquia_pide_citar_el_reglamento_cuando_el_nucleo_lo_trae() -> None:
    (g27,) = correr(
        [_caso("G27")], Recursos(LLMFalso(), "falso", agente=agente_falso()), ["agente"]
    )
    g27.articulos_citados = "LISR 151"  # el dato está en RLISR 264: se lo atribuye a la ley
    (jerarquia, *_) = criterios([g27], cargar_golden())
    assert jerarquia.pasa is False
    g27.articulos_citados = "LISR 151; RLISR 264"
    (jerarquia, *_) = criterios([g27], cargar_golden())
    assert jerarquia.pasa is True


def test_sin_filas_del_agente_no_hay_criterios() -> None:
    (fila,) = correr([_caso("G04")], Recursos(LLMFalso(), "falso"), ["sin_rag"])
    assert criterios([fila], cargar_golden()) == []
    assert tabla_criterios([]) == ""
