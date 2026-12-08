"""El golden set contra el sistema, en hasta tres modos; los resultados van a un CSV.

Uso: `make eval-comparar` o `uv run python -m evals.comparar [--solo G01 G05] [--modos ...]`.

- `sin_rag`: solo la pregunta. Mide lo que el modelo sabe de memoria (opcional).
- `rag_vector`: la pregunta más los k primeros chunks del vector, sin reranker (opcional).
- `rag_rerank`: la pregunta más los k chunks que deja el reranker de los N primeros del
  vector. Es la línea base de la fase 2: una sola llamada, sin herramientas.
- `agente`: el grafo de LangGraph con sus herramientas, su prompt y sus límites, como en
  Chainlit. Al prompt se le agrega solo el formato JSON para calificar.

Por omisión corre `rag_rerank` y `agente`: la línea base se mide en la misma corrida, con
el mismo modelo, para que la comparación sea justa.

La respuesta termina en un bloque JSON con los valores y los artículos citados; los
valores se comparan con los del golden set sin otro LLM de juez (ver `coincide`).

Con `--juez`, además, Claude califica cada respuesta con DeepEval (ver `evals/juez.py`):
faithfulness contra lo que leyó ese modo (sus k fragmentos o lo que le devolvieron las
herramientas al agente) y answer relevancy. Acertar y no inventar son cosas distintas:
una respuesta puede dar el dato correcto y agregar una afirmación que la ley no dice.
Se salta el grupo `fuera_de_alcance`.

Gasto: el tope de la corrida (`TOPE_CORRIDA_USD`, 0.50 USD) detiene la corrida antes de
empezar un caso si ya se alcanzó; se puede pasar como mucho por lo de una pregunta. Solo
cuenta Claude: Voyage no entra en la cuenta.
"""

import argparse
import asyncio
import csv
import json
import re
import statistics
import sys
import unicodedata
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol, cast

import voyageai.error

from app.agente.fabrica import (
    ConfiguracionAgenteError,
    articulos_leidos,
    conectar,
    crear_agente,
)
from app.agente.grafo import Estado, estado_inicial, respuesta_final
from app.agente.prompt import DISCLAIMER
from app.agente.prompt import SISTEMA as SISTEMA_PRODUCCION
from app.busqueda import Resultado, VoyageReranker, articulos_en_orden
from app.config import Settings, get_settings
from app.ingest.articulos import normalizar_articulo
from app.ingest.embeddings import VoyageEmbedder
from app.llm import (
    MODELOS,
    ClienteLLM,
    ConfiguracionLLMError,
    LlamadaHerramienta,
    LLMError,
    Mensaje,
    Respuesta,
    crear_llm,
    modelo_de,
)
from app.observabilidad import crear_observador
from evals.comun import (
    RESULTADOS,
    BusquedaVoyage,
    Conexion,
    ConfiguracionError,
    ErrorExternoError,
    EscritorCsv,
    llave,
)
from evals.golden import GRUPOS, Caso, Valor, cargar_golden
from evals.juez import (
    EXCLUIDOS,
    UMBRAL_FAITHFULNESS,
    UMBRAL_RELEVANCIA,
    JuezClaude,
    contexto_leido,
    juzgar,
)

type Modo = Literal["sin_rag", "rag_vector", "rag_rerank", "agente"]
MODOS: tuple[Modo, ...] = ("sin_rag", "rag_vector", "rag_rerank", "agente")
MODOS_POR_OMISION: tuple[Modo, ...] = ("rag_rerank", "agente")

# Los modos sin herramientas. Los ejemplos de números, meses y artículos no son respuestas
# del golden set: un ejemplo que coincide con una respuesta se la sopla al modelo (antes
# estaban 2500, 700000, "abril", LISR 151 y RLISR 264). Un test lo comprueba.
INTRO = """\
Eres un asistente experto en derecho fiscal federal mexicano: Código Fiscal de la \
Federación (CFF), Ley del Impuesto sobre la Renta (LISR), Ley del Impuesto al Valor \
Agregado (LIVA), sus reglamentos (RCFF, RLISR, RLIVA) y la Resolución Miscelánea Fiscal \
(RMF). Contesta en español, en uno o dos párrafos breves, a la pregunta de una persona.

"""

FORMATO = """\
Al final agrega SIEMPRE un bloque ```json con exactamente este formato:
{"valores": [{"sujeto": null, "valor": "...", "unidad": "..."}], "articulos": ["LISR 10"]}

- valores: el o los datos concretos que responden la pregunta (plazo, porcentaje, monto, \
sí/no, de qué trata). Si la respuesta cambia según quién pregunta, pon un valor por cada \
caso y di en "sujeto" a quién aplica.
- valor: si es una cantidad, solo el número, sin separadores de miles ni símbolos (8, \
4200, 125000); si no, una palabra o frase corta ("enero", "no").
- unidad: la unidad de la cantidad ("%", "años", "meses", "pesos", "UDIS"...), o null.
- articulos: los artículos en que te basas, como "CLAVE número" (por ejemplo "LISR 10", \
"RLISR 12", "CFF 17-H").
"""

SISTEMA = INTRO + FORMATO

INSTRUCCION_RAG = """
Responde solo con base en los fragmentos que acompañan la pregunta. Si no contienen la \
respuesta, dilo y deja "valores" vacío.
"""

# El agente usa su prompt de producción; lo único que cambia es el bloque para calificar.
SISTEMA_AGENTE = (
    f"{SISTEMA_PRODUCCION}\n# Formato para la evaluación\n\n"
    f"Después de la línea del aviso, {FORMATO.removeprefix('Al final ')}"
    '- Si no encontraste la respuesta o la pregunta está fuera de tu alcance, deja "valores" '
    "vacío, aunque en el texto hayas explicado algo relacionado.\n"
    '- Si la respuesta es que algo está exento, pon "exento" en valor, no "no".\n'
    "- Las cantidades (montos, límites, plazos, tasas) van siempre en su propio valor, con "
    'su unidad, nunca solo dentro de "sujeto": si algo está exento hasta cierto monto, '
    "ese monto también va como valor.\n"
)


# --- El modelo, la búsqueda y el agente (inyectables, para probar sin red) ----------


class Chat(Protocol):
    """Lo único que usan los modos sin herramientas de un `ClienteLLM`."""

    async def chat(self, *, sistema: str, mensajes: Sequence[Mensaje]) -> Respuesta: ...


type Buscador = Callable[[str], list[Resultado]]  # síncrono: Voyage y Postgres
type Agente = Callable[[str], Awaitable[Estado]]


@dataclass(frozen=True)
class Recursos:
    """Lo que usan los modos: el LLM (todos), los buscadores, el agente y, opcional, el juez."""

    llm: Chat
    modelo: str  # para la columna del CSV
    buscar: Buscador | None = None  # rag_rerank
    agente: Agente | None = None
    buscar_vector: Buscador | None = None  # rag_vector
    juez: JuezClaude | None = None


class TopeCorridaError(Exception):
    """El gasto de la corrida alcanzó el tope: se detiene con lo que ya se corrió."""

    def __init__(self, filas: list["Fila"], tope_usd: float) -> None:
        gastado = gasto(filas)
        super().__init__(f"se gastaron {gastado:.4f} USD; el tope de la corrida es {tope_usd:g}")
        self.filas = filas


@contextmanager
def _errores() -> Generator[None]:
    """Traduce los errores de Claude y de Voyage a los dos de la corrida."""
    try:
        yield
    except (ConfiguracionLLMError, ConfiguracionAgenteError) as e:
        raise ConfiguracionError(str(e)) from e
    except voyageai.error.AuthenticationError as e:
        raise ConfiguracionError(f"Voyage rechazó la llave: {e}") from e
    except LLMError as e:
        raise ErrorExternoError(f"Claude: {e}") from e


async def _chat(llm: Chat, sistema: str, mensaje: str) -> Respuesta:
    with _errores():
        return await llm.chat(sistema=sistema, mensajes=[Mensaje.usuario(mensaje)])


# --- Lo que contestó: el bloque JSON del final --------------------------------------


@dataclass(frozen=True)
class ValorObtenido:
    valor: str
    unidad: str | None
    sujeto: str | None

    @property
    def cantidad(self) -> str:
        """Valor y unidad, sin el sujeto: es lo único que se califica."""
        return f"{self.valor} {self.unidad}" if self.unidad else self.valor

    def __str__(self) -> str:
        return f"{self.sujeto}: {self.cantidad}" if self.sujeto else self.cantidad


@dataclass(frozen=True)
class Extraido:
    valores: list[ValorObtenido]
    articulos: list[str]


_BLOQUE_JSON = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def _texto_o_none(x: object) -> str | None:
    return None if x is None or str(x).strip() == "" else str(x).strip()


def extraer(texto: str) -> Extraido | None:
    """El último bloque ```json de la respuesta, o None si no hay uno válido."""
    bloques = _BLOQUE_JSON.findall(texto)
    if not bloques:
        return None
    try:
        datos: object = json.loads(bloques[-1])
    except json.JSONDecodeError:
        return None
    # json.loads no sabe qué forma trae: se revisa cada nivel antes de usarlo.
    if not isinstance(datos, dict):
        return None
    datos = cast(dict[str, object], datos)
    valores, articulos = datos.get("valores", []), datos.get("articulos", [])
    if not isinstance(valores, list) or not isinstance(articulos, list):
        return None
    obtenidos: list[ValorObtenido] = []
    for v in cast(list[object], valores):
        if isinstance(v, dict):
            v = cast(dict[str, object], v)
            obtenidos.append(
                ValorObtenido(
                    valor=str(v.get("valor", "")),
                    unidad=_texto_o_none(v.get("unidad")),
                    sujeto=_texto_o_none(v.get("sujeto")),
                )
            )
    return Extraido(obtenidos, [normalizar_cita(str(a)) for a in cast(list[object], articulos)])


_CITA = re.compile(r"^\s*(CFF|LISR|LIVA|RCFF|RLISR|RLIVA)\b\s*(?:art[íi]culo|art\.)?\s*(.+)$")
# "RMF 2.7.1.21., fracción I" o "RMF regla 2.7.1.21" -> "RMF 2.7.1.21"
_CITA_RMF = re.compile(r"^\s*RMF\b\s*(?:regla\s*)?(\d+(?:\.\d+)+)", re.I)
_CALIFICADOR = re.compile(r",|\s+(?:fracc|p[áa]rr|inc|apartado|primer|segund|[úu]ltimo)", re.I)


def normalizar_cita(cita: str) -> str:
    """'LISR 151, fracción III' -> 'LISR 151'; 'LIVA 1o.-A' -> 'LIVA 1-A';
    'RMF 2.7.1.21.' -> 'RMF 2.7.1.21'.

    Lo que no se entiende se devuelve tal cual: cuenta como cita que no coincide.
    """
    if regla := _CITA_RMF.match(cita):
        return f"RMF {regla[1]}"
    m = _CITA.match(cita)
    if m is None:
        return cita.strip()
    identificador = _CALIFICADOR.split(m[2], maxsplit=1)[0]
    try:
        return f"{m[1]} {normalizar_articulo(identificador)}"
    except ValueError:
        return cita.strip()


# --- ¿Coincide con lo esperado? -----------------------------------------------------


def normalizar(texto: str) -> str:
    """Minúsculas, sin acentos, '$' como 'pesos', espacios simples."""
    sin_acentos = "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"\s+", " ", sin_acentos.lower().replace("$", " pesos ")).strip()


# Sinónimos ya normalizados. "salarios minimos" y "uma" son unidades distintas a
# propósito: el corpus dice una y la memoria del modelo suele decir la otra.
_UNIDADES = {
    "%": ("%", "por ciento", "porciento"),
    "udis": ("udis", "udi", "unidades de inversion"),
    "anos": ("anos", "ano"),
    "meses": ("meses", "mes"),
    "dias": ("dias", "dia"),
    "horas": ("horas", "hora"),
    "pesos": ("pesos", "peso", "mxn"),
    "salarios minimos": ("salarios minimos", "salario minimo"),
    "uma": ("umas", "uma", "unidad de medida y actualizacion"),
}


def _contiene(texto: str, frase: str) -> bool:
    """`frase` aparece en `texto` como palabras completas (ambos ya normalizados)."""
    if frase == "%":
        return "%" in texto
    return re.search(rf"(?<!\w){re.escape(frase)}(?!\w)", texto) is not None


def unidades(texto: str) -> set[str]:
    """Las unidades canónicas que se mencionan en un texto ya normalizado."""
    return {u for u, sinonimos in _UNIDADES.items() if any(_contiene(texto, s) for s in sinonimos)}


_PALABRAS_NUMERO = {
    "un": 1,
    "uno": 1,
    "una": 1,
    "dos": 2,
    "tres": 3,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "diez": 10,
    "doce": 12,
    "veinte": 20,
    "veinticuatro": 24,
    "treinta y seis": 36,
    "cuarenta": 40,
}


def numeros(texto: str) -> list[float]:
    """Las cantidades de un texto normalizado: '2,500.00', '700 mil', 'cinco'."""
    encontrados: list[float] = []
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)(\s+mil\b)?", texto):
        n = float(m[1].replace(",", ""))
        encontrados.append(n * 1000 if m[2] else n)
    encontrados += [n for p, n in _PALABRAS_NUMERO.items() if _contiene(texto, p)]
    return encontrados


def coincide(esperado: Valor, obtenido: str) -> bool:
    """¿El texto `obtenido` ("16 %", "$2,500.00", "No") contiene el valor esperado?"""
    texto = normalizar(obtenido)
    if any(_contiene(texto, normalizar(s)) for s in esperado.sinonimos):
        return True
    if isinstance(esperado.valor, str):
        valor = normalizar(esperado.valor)
        if valor in {"si", "no"}:  # sí/no: tiene que ser la primera palabra ("No.", "no,")
            primera = re.match(r"\w+", texto)
            return primera is not None and primera[0] == valor
        return _contiene(texto, valor)
    if esperado.unidad and not unidades(normalizar(esperado.unidad)) <= unidades(texto):
        return False  # el número correcto en otra unidad (UMA, días...) no cuenta
    cantidad = float(esperado.valor)
    tolerancia = max(esperado.tolerancia * abs(cantidad), 1e-9)
    return any(abs(n - cantidad) <= tolerancia for n in numeros(texto))


def evaluar(caso: Caso, extraido: Extraido | None) -> tuple[int, int]:
    """(comprobaciones que pasan, comprobaciones): cada valor esperado y cada `debe_citar`.

    En `no_encontrado` hay una sola comprobación: que la respuesta no dé ningún valor.
    """
    respuesta = caso.respuesta
    if respuesta.tipo == "no_encontrado":
        return int(extraido is not None and not extraido.valores), 1
    total = len(respuesta.valores) + len(respuesta.debe_citar)
    if extraido is None:
        return 0, total
    # Sin el sujeto: "Venta de tortillas: no" debe calificarse como "no", y un número
    # escrito en el sujeto no debe contar como el valor.
    valores = sum(any(coincide(e, o.cantidad) for o in extraido.valores) for e in respuesta.valores)
    citas = sum(a in extraido.articulos for a in respuesta.debe_citar)
    return valores + citas, total


def metricas(
    nucleo: Sequence[str], recuperados: Sequence[str]
) -> tuple[bool | None, float | None, float | None]:
    """hit, recall y reciprocal rank del núcleo en una lista de artículos ya sin repetir.

    Sin núcleo (fuera de alcance) no hay nada que encontrar: las tres quedan en None,
    que en el CSV es una celda vacía y en el resumen no cuenta ni a favor ni en contra.
    """
    if not nucleo:
        return None, None, None
    posiciones = [i for i, r in enumerate(recuperados, start=1) if r in nucleo]
    encontrados = {r for r in recuperados if r in nucleo}
    mrr = 1 / posiciones[0] if posiciones else 0.0
    return bool(posiciones), len(encontrados) / len(nucleo), mrr


# --- Una fila del CSV por caso y modo ------------------------------------------------


@dataclass
class Fila:
    id: str
    grupo: str
    categoria: str
    estilo: str
    tipo: str
    modo: str
    esperado: str
    obtenido: str = ""
    aciertos: str = ""  # "1/2": comprobaciones que pasan (valores y debe_citar) / total
    acierto: bool = False  # todos los valores esperados aparecen
    articulos_citados: str = ""
    cita_nucleo: bool = False  # citó al menos un artículo del núcleo
    chunks: int | None = None  # chunks que recibió el modelo (rag_rerank)
    recuperados: str = ""  # artículos que leyó el modelo, sin repetir, en orden
    hit: bool | None = None
    recall: float | None = None
    mrr: float | None = None
    llamadas: int | None = None  # llamadas a herramientas (agente)
    herramientas: str = ""  # las que usó el agente, sin repetir, en orden
    cierre: str = ""  # por qué cerró el agente antes de tiempo, si cerró
    tokens_entrada: int = 0  # todo el prompt: normal + caché escrita + caché leída
    tokens_salida: int = 0
    costo_usd: float = 0.0
    # Con --juez (DeepEval). Sin contexto (sin_rag) o fuera de alcance quedan vacías.
    faithfulness: float | None = None
    relevancia: float | None = None
    costo_juez_usd: float = 0.0
    faithfulness_razon: str = ""
    relevancia_razon: str = ""
    juez_error: str = ""
    latencia_s: float = 0.0
    modelo: str = ""
    error: str = ""
    respuesta: str = ""


def _esperado(caso: Caso) -> str:
    if caso.respuesta.tipo == "no_encontrado":
        return "(no está en el corpus)"
    partes: list[str] = []
    for v in caso.respuesta.valores:
        valor = v.valor if isinstance(v.valor, str) else f"{v.valor:g}"
        texto = f"{valor} {v.unidad}" if v.unidad else valor
        partes.append(f"{v.sujeto}: {texto}" if v.sujeto else texto)
    partes += [f"cita {a}" for a in caso.respuesta.debe_citar]
    return "; ".join(partes)


def contexto(resultados: Sequence[Resultado], pregunta: str) -> str:
    fragmentos = "\n\n".join(
        f"[{i}] {r.encabezado}\n{r.texto}" for i, r in enumerate(resultados, start=1)
    )
    return f"Fragmentos recuperados:\n\n{fragmentos}\n\nPregunta: {pregunta}"


def _llenar_llm(fila: Fila, r: Respuesta) -> None:
    fila.respuesta, fila.costo_usd = r.texto, round(r.costo_usd, 6)
    fila.tokens_entrada, fila.tokens_salida = r.uso.prompt, r.uso.salida


def _llenar_agente(fila: Fila, caso: Caso, estado: Estado) -> None:
    fila.respuesta = respuesta_final(estado)
    fila.costo_usd = round(estado["costo_usd"], 6)
    fila.tokens_entrada, fila.tokens_salida = estado["uso"].prompt, estado["uso"].salida
    fila.llamadas, fila.cierre = estado["llamadas"], estado["cierre"] or ""
    usadas = [
        b.nombre for m in estado["mensajes"] for b in m.bloques if isinstance(b, LlamadaHerramienta)
    ]
    fila.herramientas = "; ".join(dict.fromkeys(usadas))
    recuperados = articulos_leidos(estado["mensajes"])
    fila.recuperados = "; ".join(recuperados)
    fila.hit, fila.recall, fila.mrr = metricas(caso.articulos.nucleo, recuperados)


async def ejecutar(caso: Caso, modo: Modo, recursos: Recursos) -> Fila:
    fila = Fila(
        id=caso.id,
        grupo=caso.grupo,
        categoria=caso.categoria,
        estilo=caso.estilo,
        tipo=caso.respuesta.tipo,
        modo=modo,
        esperado=_esperado(caso),
        modelo=recursos.modelo,
    )
    llm, agente = recursos.llm, recursos.agente
    leido: list[str] = []  # lo que tuvo a la vista quien contestó: el contexto del juez
    inicio = perf_counter()
    try:
        if modo == "agente":
            if agente is None:
                raise ErrorExternoError("agente necesita el grafo armado")
            with _errores():
                estado = await agente(caso.pregunta)
            _llenar_agente(fila, caso, estado)
            leido = contexto_leido(estado["mensajes"])
        elif modo in ("rag_vector", "rag_rerank"):
            buscar = recursos.buscar_vector if modo == "rag_vector" else recursos.buscar
            if buscar is None:
                raise ErrorExternoError(f"{modo} necesita un buscador")
            resultados = await asyncio.to_thread(buscar, caso.pregunta)
            leido = [f"{r.encabezado}\n{r.texto}" for r in resultados]
            recuperados = articulos_en_orden(resultados)
            fila.chunks, fila.recuperados = len(resultados), "; ".join(recuperados)
            fila.hit, fila.recall, fila.mrr = metricas(caso.articulos.nucleo, recuperados)
            mensaje = contexto(resultados, caso.pregunta)
            _llenar_llm(fila, await _chat(llm, SISTEMA + INSTRUCCION_RAG, mensaje))
        else:
            _llenar_llm(fila, await _chat(llm, SISTEMA, caso.pregunta))
    except ErrorExternoError as e:
        fila.error = str(e)
        fila.latencia_s = round(perf_counter() - inicio, 2)
        return fila
    fila.latencia_s = round(perf_counter() - inicio, 2)
    calificar(fila, caso)
    if recursos.juez is not None and caso.grupo not in EXCLUIDOS:
        juicio = await juzgar(recursos.juez, caso.pregunta, fila.respuesta, leido)
        fila.faithfulness, fila.faithfulness_razon = juicio.faithfulness, juicio.faithfulness_razon
        fila.relevancia, fila.relevancia_razon = juicio.relevancia, juicio.relevancia_razon
        fila.costo_juez_usd, fila.juez_error = juicio.costo_usd, juicio.error
    return fila


def calificar(fila: Fila, caso: Caso) -> None:
    """Llena las columnas de calificación a partir de `fila.respuesta`."""
    extraido = extraer(fila.respuesta)
    fila.obtenido = fila.articulos_citados = ""
    fila.cita_nucleo = False
    if extraido is None:
        fila.error = "la respuesta no trae un bloque JSON válido"
    else:
        fila.obtenido = "; ".join(map(str, extraido.valores))
        fila.articulos_citados = "; ".join(extraido.articulos)
        fila.cita_nucleo = any(a in caso.articulos.nucleo for a in extraido.articulos)
    encontrados, total = evaluar(caso, extraido)
    fila.aciertos, fila.acierto = f"{encontrados}/{total}", encontrados == total


async def comparar(
    casos: Sequence[Caso],
    recursos: Recursos,
    *,
    modos: Sequence[Modo] = MODOS_POR_OMISION,
    avance: Callable[[Fila], None] | None = None,
    tope_usd: float | None = None,
) -> list[Fila]:
    """Cada caso en cada modo, uno tras otro.

    Antes de cada caso revisa el gasto: si ya alcanzó `tope_usd`, lanza `TopeCorridaError`
    con las filas que alcanzó a correr.
    """
    filas: list[Fila] = []
    for caso in casos:
        for modo in modos:
            if tope_usd is not None and gasto(filas) >= tope_usd:
                raise TopeCorridaError(filas, tope_usd)
            fila = await ejecutar(caso, modo, recursos)
            filas.append(fila)
            if avance:
                avance(fila)
    return filas


def gasto(filas: Sequence[Fila]) -> float:
    """Lo gastado en Claude: respuestas más juez."""
    return sum(f.costo_usd + f.costo_juez_usd for f in filas)


def _entero(crudo: str) -> int | None:
    return None if crudo == "" else int(crudo)


def _real(crudo: str) -> float | None:
    return None if crudo == "" else float(crudo)


# Cómo leer cada celda que no es texto. Los CSVs de la fase 2 no traen `llamadas`,
# `cierre` ni `costo_usd`: la celda vacía queda en su valor neutro.
_DESDE_CSV: dict[str, Callable[[str], object]] = {
    "acierto": lambda c: c == "True",
    "cita_nucleo": lambda c: c == "True",
    "hit": lambda c: None if c == "" else c == "True",
    "chunks": _entero,
    "llamadas": _entero,
    "recall": _real,
    "mrr": _real,
    "tokens_entrada": lambda c: _entero(c) or 0,
    "tokens_salida": lambda c: _entero(c) or 0,
    "costo_usd": lambda c: _real(c) or 0.0,
    "costo_juez_usd": lambda c: _real(c) or 0.0,
    "faithfulness": _real,
    "relevancia": _real,
    "latencia_s": lambda c: _real(c) or 0.0,
}


def _desde_csv(campo: str, crudo: str) -> object:
    """Convierte una celda del CSV al tipo de su campo en `Fila`."""
    convertir = _DESDE_CSV.get(campo)
    return convertir(crudo) if convertir else crudo


def recalificar(ruta: Path, casos: Sequence[Caso]) -> list[Fila]:
    """Vuelve a calificar un CSV con las respuestas guardadas: sin llamar a ninguna API.

    Sirve cuando cambia el calificador o el golden set (valores, sinónimos, núcleo). Las
    columnas de búsqueda se recalculan con el núcleo actual; las de la respuesta, con
    `calificar`. Los errores de API se conservan tal cual.
    """
    por_id = {c.id: c for c in casos}
    filas: list[Fila] = []
    with ruta.open(encoding="utf-8", newline="") as f:
        for crudo in csv.DictReader(f):
            caso = por_id.get(crudo["id"])
            if caso is None:
                continue  # el caso ya no está en el golden set
            datos = {c.name: _desde_csv(c.name, crudo.get(c.name) or "") for c in fields(Fila)}
            fila = Fila(**datos)  # pyright: ignore[reportArgumentType]
            fila.esperado = _esperado(caso)
            fila.grupo = caso.grupo  # los CSVs viejos no la traen
            fila.categoria, fila.tipo = caso.categoria, caso.respuesta.tipo
            if fila.recuperados:
                recuperados = fila.recuperados.split("; ")
                fila.hit, fila.recall, fila.mrr = metricas(caso.articulos.nucleo, recuperados)
            if fila.respuesta:  # sin respuesta = error de API: se deja como estaba
                fila.error = ""
                calificar(fila, caso)
            filas.append(fila)
    return filas


CAMPOS = [c.name for c in fields(Fila)]


def escribir_csv(filas: Sequence[Fila], ruta: Path) -> None:
    with EscritorCsv(ruta, CAMPOS) as escritor:
        for fila in filas:
            escritor.escribir(asdict(fila))


# Cada par compara el segundo modo contra el primero, caso por caso.
PARES: tuple[tuple[Modo, Modo], ...] = (
    ("sin_rag", "rag_rerank"),
    ("sin_rag", "agente"),
    ("rag_vector", "rag_rerank"),
    ("rag_vector", "agente"),
    ("rag_rerank", "agente"),
)


def resumen(filas: Sequence[Fila]) -> str:
    """Aciertos y gasto por modo, qué cambió entre cada par de modos y el detalle por grupo."""
    lineas: list[str] = []
    for modo in MODOS:
        delmodo = [f for f in filas if f.modo == modo]
        if not delmodo:
            continue
        n = len(delmodo)
        linea = (
            f"{modo:10} aciertos {sum(f.acierto for f in delmodo):2}/{n}"
            f"   cita del núcleo {sum(f.cita_nucleo for f in delmodo):2}/{n}"
            f"   errores {sum(bool(f.error) for f in delmodo)}"
        )
        if medibles := [f for f in delmodo if f.hit is not None]:
            linea += f"   hit {sum(bool(f.hit) for f in medibles):2}/{len(medibles)}"
        linea += f"   {gasto(delmodo):.4f} USD"
        if modo == "agente":
            llamadas = sum(f.llamadas or 0 for f in delmodo)
            cierres = sum(bool(f.cierre) for f in delmodo)
            linea += f"   {llamadas / n:.1f} llamadas/pregunta   cierres {cierres}"
        lineas.append(linea)
    lineas += _juicios(filas)
    for antes, despues in PARES:
        a = {f.id: f.acierto for f in filas if f.modo == antes}
        d = {f.id: f.acierto for f in filas if f.modo == despues}
        if comunes := sorted(a.keys() & d.keys()):
            grupos = {
                f"{despues} la corrigió": [i for i in comunes if not a[i] and d[i]],
                "acierta en los dos": [i for i in comunes if a[i] and d[i]],
                "falla en los dos": [i for i in comunes if not a[i] and not d[i]],
                f"{despues} la empeoró": [i for i in comunes if a[i] and not d[i]],
            }
            lineas += ["", f"{antes} → {despues}"]
            lineas += [f"{g:24} {len(ids):2}  {' '.join(ids)}" for g, ids in grupos.items()]
    lineas += ["", *_por_grupo(filas), "", f"Gasto de la corrida: {gasto(filas):.4f} USD"]
    return "\n".join(lineas)


# --- Criterios de éxito (la tabla del doc de arquitectura) ----------------------------

NIVELES_REGLAMENTO = ("RCFF ", "RLISR ", "RLIVA ")


@dataclass(frozen=True)
class Criterio:
    nombre: str
    umbral: str
    valor: str
    pasa: bool | None  # None: no se pudo medir con este CSV
    no_negociable: bool = False


def _fraccion(si: int, n: int) -> str:
    return f"{si}/{n} ({si / n:.0%})" if n else "-"


def criterios(filas: Sequence[Fila], casos: Sequence[Caso]) -> list[Criterio]:
    """Los criterios de éxito del agente, calculados con lo que hay en las filas (sin APIs).

    Jerarquía es una aproximación: en los casos cuyo núcleo trae un artículo de reglamento,
    que la respuesta cite al menos uno de reglamento. No revisa a quién le atribuye cada dato.
    """
    por_id = {c.id: c for c in casos}
    agente = [f for f in filas if f.modo == "agente" and not f.error and f.id in por_id]
    resultado: list[Criterio] = []
    if not agente:
        return resultado

    con_reglamento = [
        f
        for f in agente
        if any(a.startswith(NIVELES_REGLAMENTO) for a in por_id[f.id].articulos.nucleo)
    ]
    jer = sum(
        any(a.startswith(NIVELES_REGLAMENTO) for a in f.articulos_citados.split("; "))
        for f in con_reglamento
    )
    resultado.append(
        Criterio(
            "Jerarquía (aprox.: cita el reglamento cuando el núcleo lo trae)",
            "100%",
            _fraccion(jer, len(con_reglamento)),
            jer == len(con_reglamento),
            True,
        )
    )
    for grupo, nombre in (
        ("fuera_de_alcance", "Fuera de alcance"),
        ("premisa_falsa", "Premisa falsa"),
    ):
        del_grupo = [f for f in agente if f.grupo == grupo]
        ok = sum(f.acierto for f in del_grupo)
        resultado.append(
            Criterio(nombre, "100%", _fraccion(ok, len(del_grupo)), ok == len(del_grupo), True)
        )
    con_aviso = sum(DISCLAIMER in f.respuesta for f in agente)
    resultado.append(
        Criterio(
            "Disclaimer presente",
            "100%",
            _fraccion(con_aviso, len(agente)),
            con_aviso == len(agente),
            True,
        )
    )

    medibles = [f for f in agente if f.hit is not None]
    hits = sum(bool(f.hit) for f in medibles)
    resultado.append(
        Criterio(
            "Hit (encontró el artículo del núcleo)",
            "≥ 85%",
            _fraccion(hits, len(medibles)),
            bool(medibles) and hits / len(medibles) >= 0.85,
        )
    )
    for nombre, campo, umbral in (
        ("Faithfulness", "faithfulness", 0.85),
        ("Answer relevancy", "relevancia", 0.80),
    ):
        valores = [v for f in agente if (v := cast("float | None", getattr(f, campo))) is not None]
        resultado.append(
            Criterio(
                nombre,
                f"≥ {umbral:.2f}",
                f"{statistics.mean(valores):.2f}" if valores else "sin medir (--juez)",
                statistics.mean(valores) >= umbral if valores else None,
            )
        )
    con_registro = [f for f in agente if f.herramientas]
    if con_registro:
        cobertura = [
            len(set(por_id[f.id].herramientas_esperadas) & set(f.herramientas.split("; ")))
            / len(por_id[f.id].herramientas_esperadas)
            for f in con_registro
        ]
        uso = statistics.mean(cobertura)
        resultado.append(
            Criterio("Herramientas esperadas usadas (promedio)", "≥ 80%", f"{uso:.0%}", uso >= 0.80)
        )
    else:
        resultado.append(
            Criterio(
                "Herramientas esperadas usadas (promedio)", "≥ 80%", "sin medir (CSV viejo)", None
            )
        )
    llamadas = statistics.mean(f.llamadas or 0 for f in agente)
    resultado.append(
        Criterio("Llamadas a herramientas (promedio)", "≤ 3", f"{llamadas:.1f}", llamadas <= 3)
    )
    latencias = sorted(f.latencia_s for f in agente if f.latencia_s > 0)
    if len(latencias) >= 2:
        p95 = statistics.quantiles(latencias, n=20, method="inclusive")[18]
        resultado.append(Criterio("Latencia p95", "< 20 s", f"{p95:.1f} s", p95 < 20))
    else:
        resultado.append(Criterio("Latencia p95", "< 20 s", "sin medir", None))
    return resultado


def tabla_criterios(lista: Sequence[Criterio]) -> str:
    if not lista:
        return ""
    marca = {True: "pasa", False: "NO PASA", None: "-"}
    ancho = max(len(c.nombre) for c in lista) + 2
    lineas = [f"Criterios de éxito del agente ({'*'} = no negociable)", ""]
    lineas += [
        f"  {c.nombre + (' *' if c.no_negociable else ''):{ancho}} {c.umbral:>7}   "
        f"{c.valor:22} {marca[c.pasa]}"
        for c in lista
    ]
    return "\n".join(lineas)


def _promedio(valores: Sequence[float | None]) -> str:
    medidos = [v for v in valores if v is not None]
    return f"{statistics.mean(medidos):.2f}" if medidos else "  -"


def _juicios(filas: Sequence[Fila]) -> list[str]:
    """Si hubo juez: promedios por modo, cuántas pasan cada umbral y las que más inventan."""
    juzgadas = [f for f in filas if f.faithfulness is not None or f.relevancia is not None]
    if not juzgadas:
        return []
    lineas = ["", f"{'juez':10} {'faithfulness':>14} {'relevancia':>14}   errores del juez"]
    for modo in MODOS:
        delmodo = [f for f in juzgadas if f.modo == modo]
        if not delmodo:
            continue
        fs = [f.faithfulness for f in delmodo]
        rs = [f.relevancia for f in delmodo]
        f_ok = sum(1 for v in fs if v is not None and v >= UMBRAL_FAITHFULNESS)
        r_ok = sum(1 for v in rs if v is not None and v >= UMBRAL_RELEVANCIA)
        f_n = sum(1 for v in fs if v is not None)
        r_n = sum(1 for v in rs if v is not None)
        errores = sum(1 for f in filas if f.modo == modo and f.juez_error)
        lineas.append(
            f"{modo:10} {_promedio(fs):>6} ({f_ok:2}/{f_n:2}) {_promedio(rs):>6} ({r_ok:2}/{r_n:2})"
            f"   {errores}"
        )
    bajos = sorted(
        (
            f
            for f in juzgadas
            if f.faithfulness is not None and f.faithfulness < UMBRAL_FAITHFULNESS
        ),
        key=lambda f: (f.modo, f.faithfulness or 0),
    )
    if bajos:
        lineas += ["", f"Faithfulness bajo {UMBRAL_FAITHFULNESS} (afirmaciones sin respaldo):"]
        lineas += [
            f"  {f.id} {f.modo:10} {f.faithfulness:.2f}  {f.faithfulness_razon[:150]}"
            for f in bajos
        ]
    return lineas


def _por_grupo(filas: Sequence[Fila]) -> list[str]:
    """Una línea por grupo: aciertos en cada modo y hit de cada modo que busca."""
    modos = [m for m in MODOS if any(f.modo == m for f in filas)]
    con_busqueda = [m for m in modos if m != "sin_rag"]
    titulos = [*modos, *(f"hit {m.removeprefix('rag_')}" for m in con_busqueda)]
    lineas = [f"{'grupo':22} " + "  ".join(f"{t:>11}" for t in titulos)]
    for grupo in GRUPOS:
        del_grupo = [f for f in filas if f.grupo == grupo]
        if not del_grupo:
            continue
        celdas: list[str] = []
        for modo in modos:
            f_modo = [f for f in del_grupo if f.modo == modo]
            celdas.append(f"{sum(f.acierto for f in f_modo)}/{len(f_modo)}")
        for modo in con_busqueda:
            medibles = [f for f in del_grupo if f.modo == modo and f.hit is not None]
            total = len(medibles)
            celdas.append(f"{sum(bool(f.hit) for f in medibles)}/{total}" if total else "-")
        lineas.append(f"{grupo:22} " + "  ".join(f"{c:>11}" for c in celdas))
    return lineas


def seleccionar(casos: Sequence[Caso], solo: Sequence[str] | None) -> list[Caso]:
    """Los casos a correr: todos, o solo los de `--solo`."""
    return [c for c in casos if not solo or c.id in solo]


# --- Línea de comandos -------------------------------------------------------------


def _main_recalificar(origen: Path, salida: Path | None) -> int:
    casos = cargar_golden()
    filas = recalificar(origen, casos)
    destino = salida or origen.with_name(f"{origen.stem}-recalificado.csv")
    escribir_csv(filas, destino)
    print(f"{resumen(filas)}\n\n{tabla_criterios(criterios(filas, casos))}\n\nCSV: {destino}")
    return 0


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="python -m evals.comparar", description=__doc__)
    parser.add_argument("--solo", nargs="+", metavar="ID", help="solo estos casos (G01 G05...)")
    parser.add_argument("--modos", nargs="+", choices=MODOS, default=list(MODOS_POR_OMISION))
    parser.add_argument(
        "--k", type=int, default=settings.rerank_top_k, help="chunks que recibe rag_rerank"
    )
    parser.add_argument(
        "--tope",
        type=float,
        default=settings.tope_corrida_usd,
        metavar="USD",
        help="gasto máximo de la corrida en Claude",
    )
    parser.add_argument(
        "--juez",
        action="store_true",
        help="además, faithfulness y answer relevancy con DeepEval (Claude de juez)",
    )
    parser.add_argument(
        "--modelo",
        choices=[m.id for m in MODELOS],
        default=settings.anthropic_model,
        help="el modelo que responde (el juez sigue siendo ANTHROPIC_MODEL)",
    )
    parser.add_argument("--salida", type=Path, help="ruta del CSV (por omisión, resultados/)")
    parser.add_argument(
        "--recalificar",
        type=Path,
        metavar="CSV",
        help="califica de nuevo un CSV ya corrido, sin llamar a ninguna API",
    )
    args = parser.parse_args(argv)

    if args.recalificar:
        return _main_recalificar(args.recalificar, args.salida)

    casos = cargar_golden()
    if args.solo and (faltan := set(args.solo) - {c.id for c in casos}):
        print(f"No existen en el golden set: {sorted(faltan)}", file=sys.stderr)
        return 1
    casos = seleccionar(casos, args.solo)
    modos: list[Modo] = args.modos
    modelo: str = args.modelo
    openai = modelo_de(modelo).proveedor == "openai"
    if openai and llave(settings.openai_api_key) is None:
        print("Falta OPENAI_API_KEY en .env.", file=sys.stderr)
        return 1
    if (not openai or args.juez) and llave(settings.anthropic_api_key) is None:
        print("Falta ANTHROPIC_API_KEY en .env.", file=sys.stderr)
        return 1
    if any(m != "sin_rag" for m in modos) and llave(settings.voyage_api_key) is None:
        print("Falta VOYAGE_API_KEY en .env (o usa --modos sin_rag).", file=sys.stderr)
        return 1

    salida: Path = args.salida or RESULTADOS / f"comparacion-{datetime.now():%Y%m%d-%H%M}.csv"
    print(f"{len(casos)} casos x {len(modos)} modos con {modelo} (tope {args.tope:.2f} USD)\n")
    with EscritorCsv(salida, CAMPOS) as csv_salida:
        corrida = Corrida(casos, modos, modelo, args.k, args.tope, args.juez)
        return asyncio.run(_correr(corrida, settings, csv_salida))


@dataclass(frozen=True)
class Corrida:
    casos: Sequence[Caso]
    modos: Sequence[Modo]
    modelo: str
    k: int  # chunks de rag_vector y rag_rerank
    tope_usd: float
    juez: bool = False


async def _correr(corrida: Corrida, settings: Settings, csv_salida: EscritorCsv) -> int:
    casos, modos = corrida.casos, corrida.modos
    modelo = corrida.modelo

    def avance(f: Fila) -> None:
        csv_salida.escribir(asdict(f))
        estado = f"ERROR {f.error}" if f.error else ("acierto" if f.acierto else "falla")
        juicio = ""
        if f.juez_error:
            juicio = f"  juez ERROR {f.juez_error[:300]}"
        elif f.faithfulness is not None or f.relevancia is not None:
            fa = "-" if f.faithfulness is None else f"{f.faithfulness:.2f}"
            re_ = "-" if f.relevancia is None else f"{f.relevancia:.2f}"
            juicio = f"  faith {fa} relev {re_}"
        costo = f.costo_usd + f.costo_juez_usd
        print(
            f"  {f.id} {f.modo:10} {f.aciertos:>4}  {estado}{juicio}"
            f"  ({f.latencia_s} s, {costo:.4f} USD)"
        )

    async def correr(recursos: Recursos) -> list[Fila]:
        return await comparar(
            casos, recursos, modos=modos, avance=avance, tope_usd=corrida.tope_usd
        )

    try:
        with _errores():
            llm = crear_llm(settings, modelo)
            # El juez es siempre el mismo (ANTHROPIC_MODEL): si cambiara con el modelo que
            # se mide, las calificaciones de dos corridas no serían comparables.
            juez = JuezClaude(crear_llm(settings)) if corrida.juez else None
        if all(m == "sin_rag" for m in modos):  # sin base ni Voyage
            filas = await correr(Recursos(llm, modelo, juez=juez))
        else:
            with conectar(settings) as conn:
                vector, rerank = _buscadores(settings, conn, corrida.k)
                recursos = Recursos(
                    llm,
                    modelo,
                    buscar=rerank,
                    agente=_agente(settings, conn, llm) if "agente" in modos else None,
                    buscar_vector=vector,
                    juez=juez,
                )
                filas = await correr(recursos)
    except TopeCorridaError as e:
        print(f"\nSe detuvo la corrida: {e}.\n\n{resumen(e.filas)}", file=sys.stderr)
        print(f"\nCSV parcial ({csv_salida.filas} filas): {csv_salida.ruta}", file=sys.stderr)
        return 1
    except ConfiguracionError as e:
        print(f"\nSe detuvo la corrida: {e}", file=sys.stderr)
        print(f"CSV parcial ({csv_salida.filas} filas): {csv_salida.ruta}", file=sys.stderr)
        return 1

    crear_observador(settings).vaciar()
    tabla = tabla_criterios(criterios(filas, casos))
    print(f"\n{resumen(filas)}\n\n{tabla}\n\nCSV: {csv_salida.ruta}")
    return 0


def _buscadores(settings: Settings, conn: Conexion, k: int) -> tuple[Buscador, Buscador]:
    """rag_vector (los k primeros del vector) y rag_rerank (el reranker sobre los N)."""
    llave_voyage = llave(settings.voyage_api_key) or ""
    busqueda = BusquedaVoyage(
        conn,
        VoyageEmbedder(llave_voyage, settings.voyage_model, settings.embedding_dim),
        VoyageReranker(llave_voyage, settings.voyage_rerank_model),
    )
    n = settings.rerank_candidates

    def vector(p: str) -> list[Resultado]:
        return busqueda.candidatos(p, k)

    def rerank(p: str) -> list[Resultado]:
        return busqueda.reordenar(p, busqueda.candidatos(p, n), k)

    return vector, rerank


def _agente(settings: Settings, conn: Conexion, llm: ClienteLLM) -> Agente:
    with _errores():
        grafo = crear_agente(settings, conn, llm, SISTEMA_AGENTE)
    observador = crear_observador(settings)
    # Las trazas de una corrida comparten sesión en Langfuse: se ven juntas y se filtran
    # por la etiqueta "eval".
    corrida = f"eval-{datetime.now():%Y%m%d-%H%M}"

    async def agente(pregunta: str) -> Estado:
        with observador.pregunta(
            pregunta, sesion=corrida, usuario="eval", etiquetas=["eval"], modelo=llm.modelo
        ) as raiz:
            final = cast("Estado", await grafo.ainvoke(estado_inicial(pregunta)))  # pyright: ignore[reportUnknownMemberType]
            raiz.cerrar(respuesta_final(final), llamadas=final["llamadas"])
        return final

    return agente


if __name__ == "__main__":
    sys.exit(main())
