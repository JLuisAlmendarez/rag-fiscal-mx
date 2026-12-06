"""Claude sin RAG frente a Claude con RAG sobre el golden set; los resultados van a un CSV.

Uso: `make eval-comparar` o `uv run python -m evals.comparar [--solo G01 G05] [--modos ...]`.

Cada caso se contesta en dos modos:

- `sin_rag`: solo la pregunta. Mide lo que el modelo sabe de memoria.
- `rag_vector`: la pregunta más los k chunks de la búsqueda vectorial. Mide el sistema.

La respuesta termina en un bloque JSON con los valores y los artículos citados; los
valores se comparan con los del golden set sin otro LLM de juez (ver `coincide`).
Gasta tokens: unas 2 llamadas a Claude y 1 a Voyage por caso.
"""

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol, Self, cast

import anthropic
import psycopg
import voyageai.error
from pydantic import SecretStr

from app.busqueda import Resultado, articulos_en_orden, buscar_vector
from app.config import get_settings
from app.ingest.articulos import normalizar_articulo
from app.ingest.embeddings import VoyageEmbedder
from evals.golden import GRUPOS, Caso, Valor, cargar_golden

type Modo = Literal["sin_rag", "rag_vector"]
MODOS: tuple[Modo, ...] = ("sin_rag", "rag_vector")
RESULTADOS = Path(__file__).resolve().parents[2] / "resultados"

SISTEMA = """\
Eres un asistente experto en derecho fiscal federal mexicano: Código Fiscal de la \
Federación (CFF), Ley del Impuesto sobre la Renta (LISR), Ley del Impuesto al Valor \
Agregado (LIVA) y sus reglamentos (RCFF, RLISR, RLIVA). Contesta en español, en uno o dos \
párrafos breves, a la pregunta de una persona.

Al final agrega SIEMPRE un bloque ```json con exactamente este formato:
{"valores": [{"sujeto": null, "valor": "...", "unidad": "..."}], "articulos": ["LISR 151"]}

- valores: el o los datos concretos que responden la pregunta (plazo, porcentaje, monto, \
sí/no, de qué trata). Si la respuesta cambia según quién pregunta, pon un valor por cada \
caso y di en "sujeto" a quién aplica.
- valor: si es una cantidad, solo el número, sin separadores de miles ni símbolos (16, \
2500, 700000); si no, una palabra o frase corta ("abril", "no").
- unidad: la unidad de la cantidad ("%", "años", "meses", "pesos", "UDIS"...), o null.
- articulos: los artículos en que te basas, como "CLAVE número" (por ejemplo "LISR 151", \
"RLISR 264", "CFF 17-H").
"""

INSTRUCCION_RAG = """
Responde solo con base en los fragmentos que acompañan la pregunta. Si no contienen la \
respuesta, dilo y deja "valores" vacío.
"""


# --- El modelo y la búsqueda (inyectables, para probar sin red) ---------------------


class ErrorExternoError(Exception):
    """Falló una API (Claude o Voyage): el caso se registra con error y se sigue."""


class ConfiguracionError(Exception):
    """Llave inválida o modelo inexistente: fallarían todos los casos, así que se detiene."""


@dataclass(frozen=True)
class Llamada:
    texto: str
    tokens_entrada: int
    tokens_salida: int


class Modelo(Protocol):
    nombre: str

    def responder(self, sistema: str, mensaje: str) -> Llamada: ...


type Buscador = Callable[[str], list[Resultado]]


class ClaudeModelo:
    def __init__(self, api_key: str, modelo: str, max_tokens: int = 8000) -> None:
        self._cliente = anthropic.Anthropic(api_key=api_key, max_retries=3)
        self.nombre = modelo
        # Holgado: si el modelo razona antes de contestar, esos tokens también cuentan.
        self._max_tokens = max_tokens

    def responder(self, sistema: str, mensaje: str) -> Llamada:
        try:
            r = self._cliente.messages.create(
                model=self.nombre,
                max_tokens=self._max_tokens,
                system=sistema,
                messages=[{"role": "user", "content": mensaje}],
            )
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise ConfiguracionError(f"Claude rechazó la llave: {e}") from e
        except anthropic.NotFoundError as e:
            raise ConfiguracionError(f"¿Existe el modelo {self.nombre!r}? {e}") from e
        except anthropic.APIError as e:
            raise ErrorExternoError(f"Claude: {e}") from e
        # La respuesta puede traer bloques de razonamiento: solo cuenta el texto.
        texto = "".join(b.text for b in r.content if b.type == "text")
        return Llamada(texto, r.usage.input_tokens, r.usage.output_tokens)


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
_CALIFICADOR = re.compile(r",|\s+(?:fracc|p[áa]rr|inc|apartado|primer|segund|[úu]ltimo)", re.I)


def normalizar_cita(cita: str) -> str:
    """'LISR 151, fracción III' -> 'LISR 151'; 'LIVA 1o.-A' -> 'LIVA 1-A'.

    Lo que no se entiende se devuelve tal cual: cuenta como cita que no coincide.
    """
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
    chunks: int | None = None  # chunks que recibió el modelo (modo RAG)
    recuperados: str = ""  # artículos de esos chunks, sin repetir, en orden
    hit: bool | None = None
    recall: float | None = None
    mrr: float | None = None
    tokens_entrada: int = 0
    tokens_salida: int = 0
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


def ejecutar(caso: Caso, modo: Modo, modelo: Modelo, buscar: Buscador | None) -> Fila:
    fila = Fila(
        id=caso.id,
        grupo=caso.grupo,
        categoria=caso.categoria,
        estilo=caso.estilo,
        tipo=caso.respuesta.tipo,
        modo=modo,
        esperado=_esperado(caso),
        modelo=modelo.nombre,
    )
    inicio = perf_counter()
    try:
        if modo == "rag_vector":
            if buscar is None:
                raise ErrorExternoError("rag_vector necesita un buscador")
            resultados = buscar(caso.pregunta)
            recuperados = articulos_en_orden(resultados)
            fila.chunks, fila.recuperados = len(resultados), "; ".join(recuperados)
            fila.hit, fila.recall, fila.mrr = metricas(caso.articulos.nucleo, recuperados)
            llamada = modelo.responder(
                SISTEMA + INSTRUCCION_RAG, contexto(resultados, caso.pregunta)
            )
        else:
            llamada = modelo.responder(SISTEMA, caso.pregunta)
    except ErrorExternoError as e:
        fila.error = str(e)
        fila.latencia_s = round(perf_counter() - inicio, 2)
        return fila
    fila.latencia_s = round(perf_counter() - inicio, 2)
    fila.tokens_entrada, fila.tokens_salida = llamada.tokens_entrada, llamada.tokens_salida
    fila.respuesta = llamada.texto
    calificar(fila, caso)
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


def comparar(
    casos: Sequence[Caso],
    modelo: Modelo,
    buscar: Buscador | None,
    modos: Sequence[Modo] = MODOS,
    avance: Callable[[Fila], None] | None = None,
) -> list[Fila]:
    filas: list[Fila] = []
    for caso in casos:
        for modo in modos:
            fila = ejecutar(caso, modo, modelo, buscar)
            filas.append(fila)
            if avance:
                avance(fila)
    return filas


def _desde_csv(campo: str, crudo: str) -> object:
    """Convierte una celda del CSV al tipo de su campo en `Fila`."""
    if campo in {"acierto", "cita_nucleo"}:
        return crudo == "True"
    if campo == "hit":
        return None if crudo == "" else crudo == "True"
    if campo in {"chunks", "tokens_entrada", "tokens_salida"}:
        return None if crudo == "" else int(crudo)
    if campo in {"recall", "mrr", "latencia_s"}:
        return None if crudo == "" else float(crudo)
    return crudo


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
            datos = {c.name: _desde_csv(c.name, crudo.get(c.name, "")) for c in fields(Fila)}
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


class EscritorCsv:
    """Escribe cada fila en cuanto termina: si la corrida se cae, lo ya pagado no se pierde."""

    def __init__(self, ruta: Path) -> None:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        self.ruta = ruta
        self.filas = 0
        self._archivo = ruta.open("w", encoding="utf-8", newline="")
        self._escritor = csv.DictWriter(self._archivo, fieldnames=[c.name for c in fields(Fila)])
        self._escritor.writeheader()

    def escribir(self, fila: Fila) -> None:
        self._escritor.writerow(asdict(fila))
        self._archivo.flush()  # a disco ya, no al cerrar
        self.filas += 1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._archivo.close()


def escribir_csv(filas: Sequence[Fila], ruta: Path) -> None:
    with EscritorCsv(ruta) as escritor:
        for fila in filas:
            escritor.escribir(fila)


def resumen(filas: Sequence[Fila]) -> str:
    """Aciertos por modo y, si están los dos modos, qué cambió con el RAG."""
    lineas: list[str] = []
    for modo in MODOS:
        delmodo = [f for f in filas if f.modo == modo]
        if not delmodo:
            continue
        n = len(delmodo)
        linea = (
            f"{modo:11} aciertos {sum(f.acierto for f in delmodo):2}/{n}"
            f"   cita del núcleo {sum(f.cita_nucleo for f in delmodo):2}/{n}"
            f"   errores {sum(bool(f.error) for f in delmodo)}"
        )
        if modo == "rag_vector":
            medibles = [f for f in delmodo if f.hit is not None]
            linea += f"   hit@k {sum(bool(f.hit) for f in medibles):2}/{len(medibles)}"
        lineas.append(linea)
    sin = {f.id: f.acierto for f in filas if f.modo == "sin_rag"}
    con = {f.id: f.acierto for f in filas if f.modo == "rag_vector"}
    if comunes := sorted(sin.keys() & con.keys()):
        grupos = {
            "el RAG la corrigió": [i for i in comunes if not sin[i] and con[i]],
            "acierta en los dos": [i for i in comunes if sin[i] and con[i]],
            "falla en los dos": [i for i in comunes if not sin[i] and not con[i]],
            "el RAG la empeoró": [i for i in comunes if sin[i] and not con[i]],
        }
        lineas.append("")
        lineas += [f"{g:20} {len(ids):2}  {' '.join(ids)}" for g, ids in grupos.items()]
    lineas += ["", *_por_grupo(filas)]
    return "\n".join(lineas)


def _por_grupo(filas: Sequence[Fila]) -> list[str]:
    """Una línea por grupo: aciertos en cada modo y, con RAG, hit de la búsqueda."""
    lineas = [f"{'grupo':22} " + "  ".join(f"{m:>10}" for m in MODOS) + f"  {'hit@k':>6}"]
    for grupo in GRUPOS:
        del_grupo = [f for f in filas if f.grupo == grupo]
        if not del_grupo:
            continue
        celdas: list[str] = []
        for modo in MODOS:
            f_modo = [f for f in del_grupo if f.modo == modo]
            celdas.append(f"{sum(f.acierto for f in f_modo)}/{len(f_modo)}" if f_modo else "-")
        con_busqueda = [f for f in del_grupo if f.hit is not None]
        hit = (
            f"{sum(bool(f.hit) for f in con_busqueda)}/{len(con_busqueda)}" if con_busqueda else "-"
        )
        lineas.append(f"{grupo:22} " + "  ".join(f"{c:>10}" for c in celdas) + f"  {hit:>6}")
    return lineas


def seleccionar(casos: Sequence[Caso], solo: Sequence[str] | None) -> list[Caso]:
    """Los casos a correr: todos, o solo los de `--solo`."""
    return [c for c in casos if not solo or c.id in solo]


# --- Línea de comandos -------------------------------------------------------------


def _llave(secreto: SecretStr | None) -> str | None:
    """La llave, o None si falta o quedó vacía en el .env (`ANTHROPIC_API_KEY=`)."""
    if secreto is None or not secreto.get_secret_value().strip():
        return None
    return secreto.get_secret_value().strip()


def _main_recalificar(origen: Path, salida: Path | None) -> int:
    filas = recalificar(origen, cargar_golden())
    destino = salida or origen.with_name(f"{origen.stem}-recalificado.csv")
    escribir_csv(filas, destino)
    print(f"{resumen(filas)}\n\nCSV: {destino}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.comparar", description=__doc__)
    parser.add_argument("--solo", nargs="+", metavar="ID", help="solo estos casos (G01 G05...)")
    parser.add_argument("--modos", nargs="+", choices=MODOS, default=list(MODOS))
    parser.add_argument("--k", type=int, default=5, help="chunks que recibe el modo RAG")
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

    settings = get_settings()

    casos = cargar_golden()
    if args.solo and (faltan := set(args.solo) - {c.id for c in casos}):
        print(f"No existen en el golden set: {sorted(faltan)}", file=sys.stderr)
        return 1
    casos = seleccionar(casos, args.solo)
    modos: list[Modo] = args.modos
    llave_claude = _llave(settings.anthropic_api_key)
    llave_voyage = _llave(settings.voyage_api_key)
    if llave_claude is None:
        print("Falta ANTHROPIC_API_KEY en .env.", file=sys.stderr)
        return 1
    if "rag_vector" in modos and llave_voyage is None:
        print("Falta VOYAGE_API_KEY en .env (o usa --modos sin_rag).", file=sys.stderr)
        return 1

    modelo = ClaudeModelo(llave_claude, settings.anthropic_model)
    salida: Path = args.salida or RESULTADOS / f"comparacion-{datetime.now():%Y%m%d-%H%M}.csv"
    print(f"{len(casos)} casos x {len(modos)} modos con {modelo.nombre}\n")

    with EscritorCsv(salida) as csv_salida:
        return _correr(casos, modelo, modos, args.k, csv_salida)


def _correr(
    casos: Sequence[Caso],
    modelo: Modelo,
    modos: Sequence[Modo],
    k: int,
    csv_salida: EscritorCsv,
) -> int:
    settings = get_settings()
    llave_voyage = _llave(settings.voyage_api_key)

    def avance(f: Fila) -> None:
        csv_salida.escribir(f)
        estado = f"ERROR {f.error}" if f.error else ("acierto" if f.acierto else "falla")
        print(f"  {f.id} {f.modo:10} {f.aciertos:>4}  {estado}  ({f.latencia_s} s)")

    try:
        if "rag_vector" not in modos or llave_voyage is None:  # no hace falta la base
            filas = comparar(casos, modelo, None, modos, avance)
        else:
            voyage = VoyageEmbedder(llave_voyage, settings.voyage_model, settings.embedding_dim)
            with psycopg.connect(settings.database_url) as conn:

                def buscar(pregunta: str) -> list[Resultado]:
                    try:
                        vector = voyage.embeber_consulta(pregunta)
                    except voyageai.error.AuthenticationError as e:
                        raise ConfiguracionError(f"Voyage rechazó la llave: {e}") from e
                    except voyageai.error.VoyageError as e:
                        raise ErrorExternoError(f"Voyage: {e}") from e
                    return buscar_vector(conn, vector, k)

                filas = comparar(casos, modelo, buscar, modos, avance)
    except ConfiguracionError as e:
        print(f"\nSe detuvo la corrida: {e}", file=sys.stderr)
        print(f"CSV parcial ({csv_salida.filas} filas): {csv_salida.ruta}", file=sys.stderr)
        return 1

    print(f"\n{resumen(filas)}\n\nCSV: {csv_salida.ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
