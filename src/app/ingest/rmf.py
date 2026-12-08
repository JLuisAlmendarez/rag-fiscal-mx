"""La Resolución Miscelánea Fiscal: del PDF del DOF a reglas y a aristas del grafo.

La RMF no tiene artículos sino reglas ("2.7.1.21."), y su PDF (el del DOF) no se parece a
los de diputados.gob.mx, así que tiene su propio lector. En lugar de adivinar con el texto
dónde empieza cada cosa, usa el formato del PDF, que es constante en las 666 páginas:

    Título 2. Código Fiscal de la Federación       negritas, centrado       → ubicación
    Capítulo 2.1. Disposiciones generales           negritas, centrado       → ubicación
    Cobro de créditos fiscales determinados …       negritas, en el margen   → nombre
    2.1.1.                                          negritas, a la izquierda → número
    Para los efectos del artículo 4o. … del CFF …   normal                   → texto
    CFF 4, 17-I, 65, RMF 2.9.3.                     cursiva, al final        → fundamento

El fundamento (la línea en cursiva) lista los artículos que la regla desarrolla: de ahí
salen las aristas RMF → ley, reglamento u otra regla, sin interpretar el texto.

Se ingesta UNA versión: la publicada en el DOF el 28-12-2025, sin las resoluciones de
modificaciones posteriores (decisión de la Fase 4: cerrar con un corpus conocido).
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict, cast

import pymupdf  # pyright: ignore[reportMissingTypeStubs]

from app.ingest.articulos import normalizar_articulo
from app.ingest.estructura import Articulo
from app.ingest.referencias import Referencia

CLAVE = "RMF"


@dataclass(frozen=True)
class Linea:
    """Un renglón del PDF con lo que importa de su formato."""

    texto: str
    x: float  # margen izquierdo, en puntos
    negritas: bool
    cursiva: bool
    encabezado_de_pagina: bool  # "DIARIO OFICIAL" y la fecha, en Times: se descartan
    con_negritas: bool = False  # al menos un tramo en negritas (los números de regla)


@dataclass(frozen=True)
class Regla(Articulo):
    """Una regla de la RMF. Es un `Articulo` para pasar por la misma tubería de chunks."""

    nombre: str = ""  # "Cobro de créditos fiscales determinados por autoridades federales"
    fundamento: str = ""  # la línea en cursiva: "CFF 4, 17-I, 65, RMF 2.9.3."

    @property
    def id(self) -> str:
        """ "2.1.1." → "2.1.1": el punto final no es parte del número."""
        return self.id_original.rstrip(".")

    @property
    def etiqueta(self) -> str:
        return f"Regla {self.id}. {self.nombre}" if self.nombre else f"Regla {self.id}"


# --- Lectura del PDF ----------------------------------------------------------------


class _Tramo(TypedDict):
    text: str
    font: str


class _Renglon(TypedDict):
    spans: list[_Tramo]
    bbox: tuple[float, float, float, float]


class _Bloque(TypedDict, total=False):
    lines: list[_Renglon]


class _Pagina(TypedDict):
    blocks: list[_Bloque]


def leer_lineas(ruta: Path) -> list[Linea]:
    """Los renglones del PDF en orden, con su fuente y su margen."""
    lineas: list[Linea] = []
    with pymupdf.open(ruta) as doc:  # pyright: ignore[reportUnknownVariableType]
        for pagina in doc:  # pyright: ignore[reportUnknownVariableType]
            datos = cast("_Pagina", pagina.get_text("dict"))  # pyright: ignore[reportUnknownMemberType]
            for bloque in datos["blocks"]:
                for renglon in bloque.get("lines", []):
                    if (linea := _linea(renglon)) is not None:
                        lineas.append(linea)
    return lineas


def _linea(renglon: _Renglon) -> Linea | None:
    tramos = [(t["text"], t["font"]) for t in renglon["spans"] if t["text"].strip()]
    if not tramos:
        return None
    # El texto, con todos los tramos: un espacio a veces es un tramo aparte (y si se
    # descarta, "párrafo" + " " + "y" queda "párrafoy").
    texto = re.sub(r"\s+", " ", "".join(t["text"] for t in renglon["spans"])).strip()
    return Linea(
        texto=texto,
        x=renglon["bbox"][0],
        # Por mayoría de caracteres: "I. Tratándose…" (marca en negritas, texto normal) no
        # es negritas; un nombre con un espacio en fuente normal sí lo es.
        negritas=_proporcion(tramos, "Bold") >= 0.8,
        # El fundamento a veces cambia a fuente normal a media línea: basta la mayoría.
        cursiva=_proporcion(tramos, "Italic") > 0.5,
        encabezado_de_pagina=all(f == "TimesNewRomanPSMT" for _, f in tramos),
        con_negritas=any("Bold" in f for _, f in tramos),
    )


def _proporcion(tramos: Sequence[tuple[str, str]], estilo: str) -> float:
    total = sum(len(t.strip()) for t, _ in tramos)
    return sum(len(t.strip()) for t, f in tramos if estilo in f) / total


# --- De renglones a reglas ----------------------------------------------------------

# "2.1.25." solo, en negritas y pegado al margen izquierdo. Los incisos numerados del texto
# ("1.", "2.") tienen un solo número y van más adentro.
_NUMERO = re.compile(r"^\d+(?:\.\d+)+\.$")
_MARGEN_NUMERO = 115.0
# El nombre de una regla va en el margen (x ≈ 156); un renglón de encabezado, centrado.
_MARGEN_ENCABEZADO = 170.0
_ENCABEZADO = re.compile(
    r"^(?P<nivel>Título|Capítulo|Sección|Subsección)\s+\d+(?:\.\d+)*\.(?:\s|$)"
)
_NIVELES = {"Título": "titulo", "Capítulo": "capitulo", "Sección": "seccion"}
_FIN = re.compile(r"^Transitorios$")
_DEROGADA = re.compile(r"^\(?\s*(?:Se deroga|Derogad[ao])\s*\.?\s*\)?\.?$", re.IGNORECASE)
# Marcas de fracción o inciso que van solas en su renglón: "I.", "a)", "1.".
_MARCA = re.compile(r"^(?:[IVXLC]+\.|[a-z]\)|\d+\.)$")
_PARTIDO_CON_GUION = re.compile(r"[A-Za-zÁÉÍÓÚáéíóúÑñ0-9]-$")
_FIN_DE_PARRAFO = re.compile(r"[.:;]$")


@dataclass
class _EnCurso:
    numero: str
    nombre: str
    ubicacion: dict[str, str | None]
    texto: list[str] = field(default_factory=lambda: [])
    cursivas: list[str] = field(default_factory=lambda: [])  # el fundamento, si nada sigue
    # Un renglón normal justo después de las cursivas: el fundamento a veces termina en
    # fuente normal ("… Ley Federal de" / "Protección al Consumidor 63"). Si la regla
    # acaba ahí, es parte del fundamento; si sigue el texto, vuelve al texto.
    cola: list[str] = field(default_factory=lambda: [])

    def agregar(self, renglones: Sequence[str]) -> None:
        """Texto de la regla: lo que estaba en espera como fundamento era texto también."""
        if renglones:
            self._en_espera_al_texto()
            self.texto.extend(renglones)

    def normal(self, linea: Linea) -> None:
        if linea.cursiva:
            if self.cola:  # cursivas, texto y otra vez cursivas: las primeras eran texto
                self._en_espera_al_texto()
            self.cursivas.append(linea.texto)
        elif self.cursivas and not self.cola:
            self.cola.append(linea.texto)
        else:
            self.agregar([linea.texto])

    def _en_espera_al_texto(self) -> None:
        self.texto.extend([*self.cursivas, *self.cola])
        self.cursivas.clear()
        self.cola.clear()


@dataclass
class _Lector:
    """Recorre los renglones una vez; cada renglón cae en uno de cinco casos."""

    reglas: list[Regla] = field(default_factory=lambda: [])
    ubicacion: dict[str, str | None] = field(
        default_factory=lambda: {"titulo": None, "capitulo": None, "seccion": None}
    )
    actual: _EnCurso | None = None
    negritas: list[str] = field(default_factory=lambda: [])  # nombre o parte del texto
    nivel: str | None = None  # el del último encabezado, para pegarle su continuación

    def leer(self, linea: Linea) -> None:
        t = linea.texto
        if linea.negritas and (m := _ENCABEZADO.match(t)):
            self._encabezado(_NIVELES.get(m["nivel"], "seccion"), t)
        elif linea.negritas and self.nivel and (t[:1].islower() or linea.x >= _MARGEN_ENCABEZADO):
            previo = self.ubicacion[self.nivel] or ""
            self.ubicacion = {**self.ubicacion, self.nivel: f"{previo} {t}"}
        elif linea.con_negritas and linea.x < _MARGEN_NUMERO and _NUMERO.match(t):
            self._nueva_regla(t)
        elif linea.negritas:
            self.nivel = None
            self.negritas.append(t)
        else:
            self.nivel = None
            self._soltar_negritas()
            if self.actual is not None:  # antes de la primera regla: el objeto de la RMF
                self.actual.normal(linea)

    def terminar(self) -> list[Regla]:
        self._soltar_negritas()
        if self.actual is not None:
            self.reglas.append(_cerrar(self.actual))
        return self.reglas

    def _encabezado(self, nivel: str, texto: str) -> None:
        self._soltar_negritas()
        # Uno nuevo reinicia los niveles de abajo; Sección y Subsección comparten nivel.
        abajo = {"titulo": ("capitulo", "seccion"), "capitulo": ("seccion",)}.get(nivel, ())
        self.ubicacion = {**self.ubicacion, nivel: texto, **dict.fromkeys(abajo)}
        self.nivel = nivel

    def _nueva_regla(self, numero: str) -> None:
        if self.actual is not None:
            self.reglas.append(_cerrar(self.actual))
        self.actual = _EnCurso(numero, " ".join(self.negritas), dict(self.ubicacion))
        self.negritas = []
        self.nivel = None

    def _soltar_negritas(self) -> None:
        if self.actual is not None:
            self.actual.agregar(self.negritas)
        self.negritas = []


def extraer_reglas(lineas: Iterable[Linea]) -> list[Regla]:
    """Parte la RMF en reglas.

    1. El cuerpo empieza en el primer "Título N." y termina en "Transitorios"; lo anterior
       es el índice y el glosario, lo posterior son los transitorios (fuera, como en las
       leyes: decisión 2). Los encabezados de página ("DIARIO OFICIAL", la fecha) se saltan.
    2. Un encabezado (Título, Capítulo, Sección, Subsección + número) va en negritas y
       puede seguir en los renglones de abajo, aun en la página siguiente. La continuación
       va centrada o empieza con minúscula ("hidrocarburos y petrolíferos"); el nombre de
       la regla que le sigue va en el margen y con mayúscula. Un encabezado nuevo reinicia
       los niveles de abajo.
    3. Una regla empieza en su número, solo en el renglón y pegado al margen. Su nombre son
       los renglones en negritas inmediatamente anteriores.
    4. Unas negritas seguidas de texto normal no eran un nombre sino parte del texto
       ("II." como marca de fracción): vuelven al texto de la regla en curso.
    5. Las cursivas al final de la regla son su fundamento. Cursivas seguidas de más texto
       eran énfasis: vuelven al texto.
    """
    lector = _Lector()
    en_cuerpo = False
    for linea in lineas:
        if linea.encabezado_de_pagina:
            continue
        if not en_cuerpo:
            en_cuerpo = (
                linea.negritas
                and linea.texto.startswith("Título ")
                and bool(_ENCABEZADO.match(linea.texto))
            )
            if not en_cuerpo:
                continue
        if linea.con_negritas and _FIN.match(linea.texto):
            break
        lector.leer(linea)
    return lector.terminar()


def _cerrar(r: _EnCurso) -> Regla:
    texto = _parrafos(r.texto)
    return Regla(
        id_original=r.numero,
        titulo=r.ubicacion["titulo"],
        capitulo=r.ubicacion["capitulo"],
        seccion=r.ubicacion["seccion"],
        texto=texto,
        derogado=bool(_DEROGADA.match(texto.strip())),
        ultima_reforma=None,  # una sola versión: la del DOF
        nombre=r.nombre,
        fundamento=" ".join([*r.cursivas, *r.cola]),
    )


def _parrafos(renglones: Sequence[str]) -> str:
    """Une renglones en párrafos separados por línea vacía (lo que espera `partir_articulo`).

    - Una marca suelta ("I.", "a)") se une con el renglón que sigue, y empieza bloque.
    - Un renglón que termina en ".", ":" o ";" cierra el párrafo.
    - Un renglón cortado con guion ("17-" / "H") se une sin espacio; los demás, con uno.
    """
    bloques: list[str] = []
    actual = ""
    marca = False
    for r in renglones:
        if _MARCA.match(r):
            if actual:
                bloques.append(actual)
            actual, marca = r, True
            continue
        if not actual:
            actual = r
        elif marca:
            actual += " " + r
        elif _PARTIDO_CON_GUION.search(actual):
            actual += r
        else:
            actual += " " + r
        marca = False
        if _FIN_DE_PARRAFO.search(r):
            bloques.append(actual)
            actual = ""
    if actual:
        bloques.append(actual)
    return "\n\n".join(bloques)


# --- Fundamento → aristas -----------------------------------------------------------

# Los ordenamientos del corpus y las siglas de los que no están: el fundamento solo usa
# siglas ("LIEPS 2", "RISAT 8"). Lo demás ("Decreto 09/12/13", "Ley de Biocombustibles
# Transitorio Tercero") no apunta a un artículo y se ignora.
_DEL_CORPUS = {"CFF", "LISR", "LIVA", "RCFF", "RLISR", "RLIVA", "RMF"}
_SIGLA = re.compile(r"(?<![\w/-])(?P<sigla>[A-Z]{2,7})(?=\s+\d)")
_REGLA = re.compile(r"^\d+(?:\.\d+)+\.?$")


def aristas_de(regla: Regla) -> list[Referencia]:
    """Las aristas que salen del fundamento de una regla.

        "CFF 32-D, RMF 2.1.36."  →  RMF 2.1.24 → CFF 32-D, RMF 2.1.24 → RMF 2.1.36

    Una sigla abre una lista; sus elementos van separados por comas hasta la siguiente
    sigla. Lo que no es un número de artículo (o de regla, después de "RMF") se salta.
    """
    fundamento = regla.fundamento
    siglas = list(_SIGLA.finditer(fundamento))
    aristas: dict[tuple[str, str], Referencia] = {}
    for i, m in enumerate(siglas):
        sigla = m["sigla"]
        fin = siglas[i + 1].start() if i + 1 < len(siglas) else len(fundamento)
        for crudo in fundamento[m.end() : fin].split(","):
            destino = _destino(sigla, crudo.strip())
            if destino is None or (sigla, destino) == (CLAVE, regla.id):
                continue
            aristas[(sigla, destino)] = Referencia(
                origen_ordenamiento=CLAVE,
                origen_articulo=regla.id,
                destino_ordenamiento=sigla,
                destino_articulo=destino,
                frase=fundamento,
                externa=sigla not in _DEL_CORPUS,
            )
    return list(aristas.values())


def _destino(sigla: str, crudo: str) -> str | None:
    if not crudo:
        return None
    if sigla == CLAVE:
        return crudo.rstrip(".") if _REGLA.match(crudo) else None
    try:
        return normalizar_articulo(crudo)
    except ValueError:
        return None  # "Transitorio Sexto", "Decreto 09/12/13", "Anexo 3"…
