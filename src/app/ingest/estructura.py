"""Del texto limpio a artículos: unir páginas, detectar encabezados y partir por artículo."""

import re
from dataclasses import dataclass
from datetime import date

from app.ingest.articulos import normalizar_articulo
from app.ingest.notas import separar_notas

# --- Unir páginas ---------------------------------------------------------------------

# Un renglón que termina en letra o dígito + guion se partió a la mitad: "17-" / "H".
_PARTIDO_CON_GUION = re.compile(r"[A-Za-zÁÉÍÓÚáéíóúÑñ0-9]-$")
# Un párrafo terminó si la línea acaba en punto, dos puntos, punto y coma, o en una
# fecha: así terminan todas las notas de reforma ("Artículo adicionado DOF 12-11-2021").
_FIN_DE_PARRAFO = re.compile(r"(?:[.:;]|\d{2}-\d{2}-\d{4})$")


def unir_paginas(paginas: list[str]) -> str:
    """Une las páginas ya limpias (salida de `limpiar_pagina`) en un solo texto.

    1. Entre páginas se deja una línea vacía si la página anterior cierra párrafo
       (su última línea termina en ".", ":", ";" o en una fecha dd-mm-aaaa, como las
       notas de reforma) o si la siguiente empieza con un artículo o un encabezado.
       Si no, la frase sigue en la página siguiente y se une con un salto normal.
       Sin esto, una nota al final de una página "se traga" el artículo que empieza
       la página siguiente, porque una nota termina en la siguiente línea vacía.
    2. En todo el texto: un renglón que termina en letra o dígito + guion se une con
       el siguiente SIN espacio ("artículo 17-" + "H del Código" -> "artículo 17-H del
       Código"). En el corpus hay 8 casos: 7 identificadores y "casa-habitación".
    """
    texto = ""
    for pagina in paginas:
        if not pagina:
            continue
        if not texto:
            texto = pagina
        elif _FIN_DE_PARRAFO.search(texto.rsplit("\n", 1)[-1]) or _empieza_bloque(pagina):
            texto += "\n\n" + pagina
        else:
            texto += "\n" + pagina

    unidas: list[str] = []
    for linea in texto.split("\n"):
        if unidas and _PARTIDO_CON_GUION.search(unidas[-1]):
            unidas[-1] += linea
        else:
            unidas.append(linea)
    return "\n".join(unidas)


# --- Artículos ------------------------------------------------------------------------

_SUFIJO = (
    r"(?:[A-Z](?![A-Za-zÁÉÍÓÚáéíóú])"
    r"|(?i:bis|ter|qu[áa]ter|quinquies|quintus|sexies|septies|octies)\b)"
)
# "Artículo" con mayúscula + identificador + ".-" o "." (o "-"). Sin ese terminador
# no es un inicio: "Artículo 192 de este Código." es una referencia partida.
_INICIO_ARTICULO = re.compile(
    rf"^Artículo\s+(?P<id>\d+o?(?:\.?-?\s?{_SUFIJO})*)\s*(?:\.-|\.|-)(?:\s|$)"
)
_DEROGADO = re.compile(r"^\(?\s*(?:Se deroga|Derogad[oa])\s*\.?\s*\)?\.?$", re.IGNORECASE)

# --- Encabezados ----------------------------------------------------------------------

_ORDINAL = (
    r"(?i:[IVXLC]+|primer[oa]?|segund[oa]|tercer[oa]?|cuart[oa]|quint[oa]|sext[oa]"
    r"|s[ée]ptim[oa]|octav[oa]|noven[oa]|d[ée]cim[oa](?:\s+(?:primer[oa]|segund[oa]))?"
    r"|[úu]nic[oa])"
)
# El encabezado ocupa la línea completa y sólo trae palabra + número (+ BIS).
# "Capítulo II de este Título." no es encabezado: es una referencia partida.
_ENCABEZADO = re.compile(
    rf"^(?P<nivel>(?i:t[íi]tulo|cap[íi]tulo|secci[óo]n))\s+{_ORDINAL}(?:\s+(?i:bis))?$"
)


def _empieza_bloque(pagina: str) -> bool:
    primera = pagina.split("\n", 1)[0]
    return bool(_INICIO_ARTICULO.match(primera) or _ENCABEZADO.match(primera))


# --- Fin del cuerpo -------------------------------------------------------------------

# Después de esto vienen transitorios y decretos de reforma: quedan fuera (decisión 2).
_FIN_DEL_CUERPO = re.compile(
    r"^(?:TRANSITORIOS?|Transitorios?|DISPOSICIONES DE VIGENCIA TEMPORAL"
    r"|DISPOSICIONES TRANSITORIAS)\b"
)


@dataclass(frozen=True)
class Articulo:
    """Un artículo del cuerpo de una norma, con su ubicación en la estructura."""

    id_original: str  # como viene en el PDF: "1o.-A"
    titulo: str | None  # "TÍTULO II — De las Personas Morales"
    capitulo: str | None
    seccion: str | None
    texto: str  # desde "Artículo …" hasta antes del siguiente artículo o encabezado, sin notas
    derogado: bool
    ultima_reforma: date | None  # la fecha más reciente de sus notas de reforma

    @property
    def id(self) -> str:
        """Identificador canónico ("1-A Bis"): el mismo que usan las referencias."""
        return normalizar_articulo(self.id_original)

    @property
    def etiqueta(self) -> str:
        """Cómo se nombra en el encabezado del chunk: "Artículo 1o.-A"."""
        return f"Artículo {self.id_original.rstrip('.-')}"


def _nivel(linea: str) -> str:
    return linea.split(maxsplit=1)[0].lower().translate(str.maketrans("íó", "io"))


def _leer_encabezado(lineas: list[str], i: int) -> tuple[str, int]:
    """Lee el encabezado de la línea i y su nombre; regresa (etiqueta, siguiente línea)."""
    nombre: list[str] = []
    j = i + 1
    while j < len(lineas) and lineas[j] != "" and not _INICIO_ARTICULO.match(lineas[j]):
        nombre.append(lineas[j].strip())
        j += 1
    nombre_limpio, _ = separar_notas("\n".join(nombre))
    nombre = [x for x in nombre_limpio.split("\n") if x]
    return lineas[i].strip() + (" — " + " ".join(nombre) if nombre else ""), j


def _armar_articulo(
    renglones: list[str], id_original: str, ubicacion: dict[str, str | None]
) -> Articulo:
    """Quita las notas del artículo y detecta si está derogado."""
    cuerpo, fechas = separar_notas("\n".join(renglones).strip())
    con_texto = [x for x in cuerpo.split("\n") if x.strip()]
    resto = _INICIO_ARTICULO.sub("", con_texto[0], count=1).strip()
    return Articulo(
        id_original=id_original,
        titulo=ubicacion["titulo"],
        capitulo=ubicacion["capitulo"],
        seccion=ubicacion["seccion"],
        texto=cuerpo,
        derogado=len(con_texto) == 1 and bool(_DEROGADO.match(resto)),
        ultima_reforma=max(fechas) if fechas else None,
    )


def extraer_articulos(texto: str) -> list[Articulo]:
    """Parte el texto de una norma (ya unido con `unir_paginas`) en artículos.

    Las notas de reforma pueden venir en el texto: se quitan de CADA artículo con
    `separar_notas`, y la fecha más reciente queda en `ultima_reforma` (decisión 5).
    También se quitan del nombre de los encabezados ("Capítulo adicionado DOF …").

    Reglas:
    1. Un artículo empieza en una línea "Artículo <id>." o "Artículo <id>.-".
       Los artículos se cuentan a partir del primer "Artículo 1": lo anterior es el
       preámbulo del decreto. Los encabezados del preámbulo SÍ cuentan, porque
       "TÍTULO I" suele ir justo antes del artículo 1.
    2. Un encabezado es una línea completa "TÍTULO/CAPÍTULO/SECCIÓN + número"
       precedida por una línea vacía. Su nombre son las líneas que le siguen hasta la
       siguiente línea vacía (puede no tener nombre).
    3. Un título nuevo reinicia capítulo y sección; un capítulo nuevo reinicia sección.
    4. El artículo termina antes del siguiente artículo, encabezado o fin del cuerpo.
    5. El cuerpo termina en la primera línea de transitorios o de disposiciones
       transitorias o de vigencia temporal (decisión 2: quedan fuera).
    6. Un artículo está derogado si su único texto es "(Se deroga)." o "Derogado.".
    """
    lineas = texto.split("\n")
    articulos: list[Articulo] = []
    ubicacion: dict[str, str | None] = {"titulo": None, "capitulo": None, "seccion": None}
    actual: list[str] = []  # renglones del artículo en curso
    id_actual = ""
    ubicacion_actual = dict(ubicacion)

    def cerrar() -> None:
        if actual:
            articulos.append(_armar_articulo(actual, id_actual, ubicacion_actual))
            actual.clear()

    i = 0
    while i < len(lineas):
        linea = lineas[i]
        empezo = bool(articulos) or bool(actual)
        if empezo and _FIN_DEL_CUERPO.match(linea):
            break

        if (i == 0 or lineas[i - 1] == "") and _ENCABEZADO.match(linea):
            cerrar()
            etiqueta, i = _leer_encabezado(lineas, i)
            nivel = _nivel(linea)
            if nivel == "titulo":
                ubicacion.update(titulo=etiqueta, capitulo=None, seccion=None)
            elif nivel == "capitulo":
                ubicacion.update(capitulo=etiqueta, seccion=None)
            else:
                ubicacion["seccion"] = etiqueta
            continue

        m = _INICIO_ARTICULO.match(linea)
        if m and (empezo or re.fullmatch(r"1o?", m["id"])):
            cerrar()
            id_actual = m["id"]
            ubicacion_actual = dict(ubicacion)
            actual.append(linea)
        elif actual:
            actual.append(linea)
        i += 1

    cerrar()
    return articulos
