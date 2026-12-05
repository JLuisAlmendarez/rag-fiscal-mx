"""Referencias entre artículos: las aristas del grafo ("artículo 27 de la Ley" -> LISR 27)."""

import re
from dataclasses import dataclass

from app.ingest.articulos import normalizar_articulo
from app.ingest.estructura import Articulo

# --- Qué ordenamiento es cada nombre --------------------------------------------------

# Los nombres completos de las normas del corpus, del más largo al más corto: así
# "Reglamento del Código Fiscal de la Federación" no se confunde con el CFF.
_DEL_CORPUS = [
    ("Reglamento del Código Fiscal de la Federación", "RCFF"),
    ("Reglamento de la Ley del Impuesto sobre la Renta", "RLISR"),
    ("Reglamento de la Ley del Impuesto al Valor Agregado", "RLIVA"),
    ("Código Fiscal de la Federación", "CFF"),
    ("Ley del Impuesto sobre la Renta", "LISR"),
    ("Ley del Impuesto al Valor Agregado", "LIVA"),
    ("LISR", "LISR"),
    ("LIVA", "LIVA"),
    ("CFF", "CFF"),
]
# Cómo llama cada reglamento a su ley ("Ley, la Ley del Impuesto sobre la Renta").
_TERMINO_DEFINIDO = {"RLISR": ("Ley", "LISR"), "RLIVA": ("Ley", "LIVA"), "RCFF": ("Código", "CFF")}
# "el Reglamento de esta Ley" desde una ley apunta a su reglamento.
_SU_REGLAMENTO = {"LISR": "RLISR", "LIVA": "RLIVA", "CFF": "RCFF"}

_CONECTOR = r"(?:de|del|de\s+la|de\s+los|de\s+las|y|e|o|para|sobre|en|el|la|los|al|a)"
# Nombre de una norma externa: "Ley"/"Código"/"Constitución" + palabras con mayúscula,
# unidas por conectores: "Ley del Impuesto Especial sobre Producción y Servicios".
_NOMBRE_DE_NORMA = re.compile(
    rf"(?:Ley|C[óo]digo|Constituci[óo]n)(?:\s+(?:{_CONECTOR}\s+){{0,2}}[A-ZÁÉÍÓÚ][a-záéíóúñ]+)+"
)
# Después del nombre de la LISR: la ley de 2002, ya abrogada (decisión 7).
_ABROGADA = re.compile(r"^\s*,?\s*(?:que\s+se\s+abroga|vigente\s+hasta|abrogada)", re.IGNORECASE)

_PROPIO = re.compile(
    r"^(?:de|del)\s+(?:esta\s+[Ll]ey|la\s+presente\s+Ley|este\s+(?:C[óo]digo|Reglamento|ordenamiento)"
    r"|el\s+presente\s+(?:C[óo]digo|Reglamento|ordenamiento)"
    r"|presente\s+(?:C[óo]digo|Reglamento|ordenamiento))\b"
)
_ANAFORA = re.compile(
    r"^(?:de|del)\s+(?:la\s+misma(?:\s+Ley)?|el\s+mismo(?:\s+ordenamiento)?|mismo(?:\s+ordenamiento)?"
    r"|dich[oa]\s+(?:Ley|C[óo]digo|ordenamiento)|la\s+citada\s+Ley|el\s+citado\s+(?:C[óo]digo|ordenamiento)"
    r"|la\s+[Ll]ey\s+citada|el\s+ordenamiento\s+antes\s+citado|ordenamiento\s+antes\s+citado"
    r"|citado\s+(?:C[óo]digo|ordenamiento)|la\s+propia\s+Ley|el\s+propio\s+(?:C[óo]digo|ordenamiento)"
    r"|propio\s+(?:C[óo]digo|ordenamiento))\b"
)
# "inciso g), ambos del presente Código"
_CUANTIFICADOR = re.compile(r"^(?:ambos|ambas|todos|todas)\s+(?=de)")
_REGLAMENTO_PROPIO = re.compile(r"^del\s+Reglamento\s+de\s+(?:esta\s+Ley|este\s+C[óo]digo)\b")
_NOMBRADO = re.compile(r"^(?:de|del)\s+(?:la|el)?\s*")
# "de la Ley" / "del Código" sin nada más: el término definido de un reglamento.
_TERMINO = re.compile(
    r"^(?:de\s+la\s+(?P<ley>Ley)|del\s+(?P<codigo>C[óo]digo))\b"
    r"(?!\s+(?:(?:del|de\s+la|de\s+los|de|para|sobre)\s+)?[A-ZÁÉÍÓÚ])"
)

# --- Lectura de la lista de artículos -------------------------------------------------

_INICIO = re.compile(r"\bart[íi]culos?\s+(?=\d)", re.IGNORECASE)
# En una referencia, la letra va unida con guion ("18-A", "1o.-A") y sola: así ni
# "artículo 10. A partir" ni "artículo 10. VII." se leen como artículos con letra.
_LETRA = r"\.?-\s?[A-Z](?![A-Za-zÁÉÍÓÚáéíóúñ])"
_PALABRA = r"[\s.\-]{0,2}(?i:bis|ter|qu[áa]ter|quinquies|quintus|sexies|septies|octies)\b"
_TOKEN = re.compile(
    rf"(?P<id>\d+o?(?:{_LETRA})?(?:{_PALABRA})?\.?(?![\d,]\d))"
    r"|(?P<romano>\b[IVXLC]+\b\.?)"
    r"|(?P<inciso>\b[a-z]\))"
    r"|(?P<numeral>\bnumeral(?:es)?\b)"
    r"|(?P<calificador>(?i:\bfracci[oó]n(?:es)?\b|\b(?:sub)?incisos?\b|\bp[áa]rrafos?\b|\bapartados?\b)"
    r"|\b(?:ante)?pen[úu]ltim[oa]s?\b|\b[úu]ltim[oa]s?\b|\bprimer[oa]?s?\b|\bsegund[oa]s?\b"
    r"|\btercer[oa]?s?\b|\bcuart[oa]s?\b|\bquint[oa]s?\b|\bsext[oa]s?\b|\bs[ée]ptim[oa]s?\b"
    r"|\boctav[oa]s?\b|\bnoven[oa]s?\b|\bd[ée]cim[oa]s?\b|\bApartado\s+[A-Z]\b|\b[A-Z]\b)"
    r"|(?P<rango>\bal?\b)"
    r"|(?P<separador>,|;|\by\b|\be\b|\bo\b|\bu\b)"
    r"|(?P<espacio>\s+)"
)


@dataclass(frozen=True)
class Referencia:
    """Una fila de la tabla `referencias`."""

    origen_ordenamiento: str
    origen_articulo: str
    destino_ordenamiento: str  # clave del corpus ("LISR") o nombre de una norma externa
    destino_articulo: str
    frase: str
    externa: bool


def _leer_lista(texto: str, inicio: int) -> tuple[list[str], int]:
    """Lee "8, 18, fracción IX, 44 y 45" y regresa (["8","18","44","45"], fin)."""
    ids: list[str] = []
    pos = inicio
    fin = inicio
    en_numerales = False
    rango_pendiente = False
    while pos < len(texto):
        m = _TOKEN.match(texto, pos)
        if m is None or m.end() == pos:
            break
        tipo = m.lastgroup
        if tipo == "id":
            if en_numerales and m["id"].rstrip(".").isdigit():
                pass  # "numerales 1 y 2": no son artículos
            else:
                try:
                    if rango_pendiente and ids:
                        ids.extend(_expandir_rango(ids[-1], m["id"]))
                    else:
                        ids.append(normalizar_articulo(m["id"]))
                except ValueError:
                    pass  # identificador irreconocible: se salta esta mención, no la ingesta
            rango_pendiente = False
            fin = m.end()
        elif tipo == "numeral":
            en_numerales = True
        elif tipo in ("romano", "inciso", "calificador"):
            en_numerales = False
            fin = m.end()
        elif tipo == "rango":
            rango_pendiente = True
        elif tipo == "separador" and m.group(0) == ";":
            en_numerales = False
        pos = m.end()
    return ids, fin


def _expandir_rango(desde: str, hasta_crudo: str) -> list[str]:
    """ "197 al 202" -> 198..202 (el 197 ya está en la lista). Solo números simples."""
    hasta = normalizar_articulo(hasta_crudo)
    if desde.isdigit() and hasta.isdigit() and 0 < int(hasta) - int(desde) <= 60:
        return [str(n) for n in range(int(desde) + 1, int(hasta) + 1)]
    return [hasta]


_Resultado = tuple[str | None, bool, int]  # (destino, es_externa, largo de la frase)


def _por_reglamento_propio(
    origen: str, resto: str, _: tuple[str, bool] | None
) -> _Resultado | None:
    if m := _REGLAMENTO_PROPIO.match(resto):
        return _SU_REGLAMENTO.get(origen), False, m.end()
    return None


def _por_propio(origen: str, resto: str, _: tuple[str, bool] | None) -> _Resultado | None:
    if m := _PROPIO.match(resto):
        return origen, False, m.end()
    return None


def _por_anafora(origen: str, resto: str, ultimo: tuple[str, bool] | None) -> _Resultado | None:
    if m := _ANAFORA.match(resto):
        destino, externa = ultimo or (origen, False)
        return destino, externa, m.end()
    return None


def _por_termino_definido(origen: str, resto: str, _: tuple[str, bool] | None) -> _Resultado | None:
    if not (m := _TERMINO.match(resto)):
        return None
    termino = "Ley" if m["ley"] else "Código"
    definido = _TERMINO_DEFINIDO.get(origen)
    if definido and definido[0] == termino:
        return definido[1], False, m.end()
    if termino == "Código" and origen == "CFF":
        return "CFF", False, m.end()
    return None, False, m.end()  # "la Ley" desde una ley: ambiguo, sin arista


def _por_nombre(_: str, resto: str, __: tuple[str, bool] | None) -> _Resultado | None:
    if not (m := _NOMBRADO.match(resto)):
        return None
    tras = resto[m.end() :]
    for nombre, clave in _DEL_CORPUS:
        if tras[: len(nombre)].lower() == nombre.lower():
            largo = m.end() + len(nombre)
            if clave == "LISR" and _ABROGADA.match(resto[largo:]):
                return None, False, largo  # la LISR de 2002 (decisión 7)
            return clave, False, largo
    if n := _NOMBRE_DE_NORMA.match(tras):
        return n.group(0), True, m.end() + n.end()
    return None


_REGLAS = [_por_reglamento_propio, _por_propio, _por_anafora, _por_termino_definido, _por_nombre]


def _destino(origen: str, resto: str, ultimo: tuple[str, bool] | None) -> _Resultado:
    """Decide a qué norma apunta `resto`, el texto que sigue a la lista de artículos.

    Prueba las reglas en orden y usa la primera que reconozca la frase. Un
    cuantificador ("ambos del presente Código") se salta y se resuelve lo que sigue.
    """
    salto = 0
    if c := _CUANTIFICADOR.match(resto):
        salto = c.end()
    for regla in _REGLAS:
        resultado = regla(origen, resto[salto:], ultimo)
        if resultado is not None:
            destino, externa, largo = resultado
            return destino, externa, salto + largo
    return None, False, 0


def extraer_referencias(ordenamiento: str, articulo: Articulo) -> list[Referencia]:
    """Encuentra las referencias a otros artículos dentro de un artículo.

    1. Una referencia empieza con "artículo" o "artículos" seguido de un número.
    2. La lista se lee palabra por palabra: números de artículo, fracciones,
       incisos, párrafos, apartados y numerales, separados por comas, "y", "o".
       Solo los números son artículos; los de "numeral 2" no. "197 al 202" es un rango.
    3. Justo después de la lista va el destino:
       - "de esta Ley", "de este Código/Reglamento", "de la presente Ley": la misma norma.
       - "de la Ley" / "del Código": el término definido del reglamento (RLISR y RLIVA
         -> su ley; RCFF -> CFF). Desde una ley es ambiguo y no genera arista.
       - El nombre de una norma del corpus ("del Código Fiscal de la Federación").
       - "de la misma", "dicha Ley": la última norma mencionada en el artículo.
       - "la Ley del Impuesto sobre la Renta que se abroga": sin arista (decisión 7).
       - Cualquier otra "Ley …"/"Código …": norma externa (decisión 8).
    4. Sin destino reconocible no se crea arista.
    """
    texto = re.sub(r"\s+", " ", articulo.texto)
    referencias: list[Referencia] = []
    vistos: set[tuple[str, str, str]] = set()
    ultimo: tuple[str, bool] | None = None

    for m in _INICIO.finditer(texto):
        if m.start() == 0:
            continue  # el título del propio artículo ("Artículo 27. …") no es referencia
        ids, fin = _leer_lista(texto, m.end())
        if not ids:
            continue
        separacion = re.match(r"[\s,]*", texto[fin:])
        inicio_destino = fin + (separacion.end() if separacion else 0)
        destino, externa, largo = _destino(ordenamiento, texto[inicio_destino:], ultimo)
        if destino is None:
            continue
        ultimo = (destino, externa)
        frase = texto[m.start() : inicio_destino + largo].strip()
        for destino_articulo in ids:
            clave = (destino, destino_articulo, frase)
            if clave in vistos:
                continue
            vistos.add(clave)
            referencias.append(
                Referencia(
                    origen_ordenamiento=ordenamiento,
                    origen_articulo=articulo.id,
                    destino_ordenamiento=destino,
                    destino_articulo=destino_articulo,
                    frase=frase,
                    externa=externa,
                )
            )
    return referencias
