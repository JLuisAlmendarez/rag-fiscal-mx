"""De artículos a chunks: los artículos largos se parten, y cada parte conserva su contexto."""

import hashlib
import math
import re
from dataclasses import dataclass
from datetime import date

from app.ingest.estructura import Articulo

NIVELES = {
    "CFF": "ley",
    "LISR": "ley",
    "LIVA": "ley",
    "RCFF": "reglamento",
    "RLISR": "reglamento",
    "RLIVA": "reglamento",
}

# Aproximación: en estos textos en español, un token mide unos 4.2 caracteres.
# Basta para decidir dónde partir; no se usa para cobrar ni para límites duros.
CARACTERES_POR_TOKEN = 4.2

_FRACCION = re.compile(r"^[IVXLC]+\.-?(?:\s|$)")
_OMISION = "[…]"


def texto_para_embedding(encabezado: str, texto: str) -> str:
    """Lo que se convierte en vector. La carga lo rearma desde las columnas de la base."""
    return f"{encabezado}\n\n{texto}"


def estimar_tokens(texto: str) -> int:
    return math.ceil(len(texto) / CARACTERES_POR_TOKEN)


@dataclass(frozen=True)
class Chunk:
    """Una fila de la tabla `chunks`."""

    ordenamiento: str
    nivel: str
    titulo: str | None
    capitulo: str | None
    articulo: str  # identificador canónico: "27", "1-A Bis"
    parte: int  # 0 si el artículo cabe completo
    total_partes: int
    encabezado: str  # ubicación completa, termina en "Artículo 27 (parte 3 de 7)"
    texto: str  # lo que lee el agente; en partes > 0 empieza con el primer párrafo
    derogado: bool
    ultima_reforma: date | None

    @property
    def para_embedding(self) -> str:
        """El texto que se convierte en vector: encabezado + texto."""
        return texto_para_embedding(self.encabezado, self.texto)

    @property
    def hash(self) -> str:
        """sha256 de lo que se embebe: si no cambia, no hay que volver a embeber."""
        return hashlib.sha256(self.para_embedding.encode("utf-8")).hexdigest()


def _encabezado(ordenamiento: str, articulo: Articulo, parte: int, total: int) -> str:
    niveles = [x for x in (articulo.titulo, articulo.capitulo, articulo.seccion) if x]
    etiqueta = f"Artículo {articulo.id_original.rstrip('.-')}"
    if total > 1:
        etiqueta += f" (parte {parte + 1} de {total})"
    return " › ".join([ordenamiento, *niveles, etiqueta])


def _agrupar(bloques: list[str], maximo: int) -> list[list[str]]:
    """Junta bloques (párrafos o fracciones) en grupos de hasta `maximo` tokens.

    Se corta antes de un bloque si con él el grupo pasaría de `maximo`, o si el bloque
    empieza una fracción y el grupo ya lleva más del 60 % del máximo: así los cortes
    caen, de preferencia, donde empieza una fracción.
    """
    grupos: list[list[str]] = []
    actual: list[str] = []
    for bloque in bloques:
        if actual:
            tamano_actual = estimar_tokens("\n\n".join(actual))
            con_bloque = estimar_tokens("\n\n".join([*actual, bloque]))
            empieza_fraccion = bool(_FRACCION.match(bloque))
            if con_bloque > maximo or (empieza_fraccion and tamano_actual > 0.6 * maximo):
                grupos.append(actual)
                actual = []
        actual.append(bloque)
    if actual:
        grupos.append(actual)
    return grupos


def partir_articulo(ordenamiento: str, articulo: Articulo, maximo: int = 1000) -> list[Chunk]:
    """Convierte un artículo en uno o más chunks.

    1. Si el artículo cabe en `maximo` tokens, es un solo chunk (parte 0).
    2. Si no, se parte por bloques separados por línea vacía (párrafos o fracciones),
       cortando de preferencia donde empieza una fracción. En el corpus ningún bloque
       pasa de 800 tokens, así que nunca hay que partir una frase.
    3. Cada parte después de la primera empieza con el primer párrafo del artículo y
       "[…]": ahí suele estar de qué trata ("deberán reunir los siguientes requisitos:").
       El espacio de ese párrafo se descuenta del máximo.
    4. El encabezado dice dónde está el chunk y, si se partió, qué parte es.
    """
    bloques = [b for b in articulo.texto.split("\n\n") if b.strip()]

    if estimar_tokens(articulo.texto) <= maximo or len(bloques) == 1:
        grupos = [bloques]
    else:
        intro = bloques[0]
        disponible = maximo - estimar_tokens(f"{intro}\n\n{_OMISION}\n\n")
        primera = _agrupar(bloques, maximo)[0]
        resto = bloques[len(primera) :]
        grupos = [primera, *_agrupar(resto, disponible)]

    total = len(grupos)
    chunks: list[Chunk] = []
    for parte, grupo in enumerate(grupos):
        texto = "\n\n".join(grupo)
        if parte > 0:
            texto = f"{bloques[0]}\n\n{_OMISION}\n\n{texto}"
        chunks.append(
            Chunk(
                ordenamiento=ordenamiento,
                nivel=NIVELES[ordenamiento],
                titulo=articulo.titulo,
                capitulo=articulo.capitulo,
                articulo=articulo.id,
                parte=parte,
                total_partes=total,
                encabezado=_encabezado(ordenamiento, articulo, parte, total),
                texto=texto,
                derogado=articulo.derogado,
                ultima_reforma=articulo.ultima_reforma,
            )
        )
    return chunks
