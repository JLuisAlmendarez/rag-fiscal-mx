"""El golden set: preguntas con respuesta verificable, amarradas al texto del corpus.

Cada caso dice qué artículos debe recuperar la búsqueda (`articulos`), qué valor debe
contener la respuesta (`respuesta`) y de qué frase literal del corpus sale ese valor
(`evidencia`). El test `tests/test_golden.py` comprueba contra los PDFs que los artículos
existen, que su vigencia es la esperada y que cada cita aparece en su artículo.

Los casos se agrupan en seis subsecciones de 5 (`grupo`), cada una para probar un rasgo
del RAG.
"""

import re
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ingest.articulos import normalizar_articulo
from app.ingest.chunks import NIVELES

RUTA_GOLDEN = Path(__file__).resolve().parent / "golden.yaml"

type Grupo = Literal[
    "brecha_vocabulario",
    "puente_ley_reglamento",
    "ambigua",
    "por_numero",
    "fuera_de_alcance",
    "premisa_falsa",
    "rmf",
]
type Categoria = Literal["ley", "reglamento", "ley+reglamento", "rmf", "ninguno"]
type Estilo = Literal["precisa", "coloquial"]
type TipoRespuesta = Literal[
    "dato", "umbral", "calculo", "atribucion", "no_encontrado", "premisa_falsa"
]
type Herramienta = Literal["buscar", "buscar_articulo", "reglamentacion_de", "reglas_de", "ley_de"]

GRUPOS: tuple[Grupo, ...] = (
    "brecha_vocabulario",
    "puente_ley_reglamento",
    "ambigua",
    "por_numero",
    "fuera_de_alcance",
    "premisa_falsa",
    "rmf",
)

# "LISR 151", "RLIVA 10-A", "CFF 17-H Bis", "RMF 2.7.1.21": clave + identificador canónico.
_REFERENCIA = re.compile(r"^(?P<clave>[A-Z]+) (?P<articulo>\S.*)$")
_REGLA = re.compile(r"^\d+(?:\.\d+)+$")


def separar_referencia(referencia: str) -> tuple[str, str]:
    """'LISR 151' -> ('LISR', '151'). Exige la forma canónica que usa la tabla chunks."""
    m = _REFERENCIA.match(referencia)
    if m is None or m["clave"] not in NIVELES:
        raise ValueError(f"referencia inválida: {referencia!r} (se espera 'CLAVE artículo')")
    if m["clave"] == "RMF":  # una regla: "2.7.1.21", sin punto final
        if not _REGLA.match(m["articulo"]):
            raise ValueError(f"{referencia!r}: una regla se escribe como 'RMF 2.7.1.21'")
        return m["clave"], m["articulo"]
    if normalizar_articulo(m["articulo"]) != m["articulo"]:
        raise ValueError(
            f"{referencia!r} no está en forma canónica: "
            f"usa {m['clave']} {normalizar_articulo(m['articulo'])}"
        )
    return m["clave"], m["articulo"]


def _referencias_validas(referencias: list[str]) -> list[str]:
    for referencia in referencias:
        separar_referencia(referencia)
    if len(set(referencias)) != len(referencias):
        raise ValueError(f"artículos repetidos: {referencias}")
    return referencias


class _Modelo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Valor(_Modelo):
    """Un dato que la respuesta debe contener."""

    valor: str | float
    unidad: str | None = None  # "%", "años", "UDIS"...; se compara con sinónimos
    sujeto: str | None = None  # a quién aplica, cuando la respuesta depende de eso
    sinonimos: list[str] = Field(default_factory=list[str])  # otras formas válidas, literales
    tolerancia: float = 0  # diferencia relativa aceptada en cantidades (para `calculo`)


class Respuesta(_Modelo):
    tipo: TipoRespuesta
    valores: list[Valor] = Field(default_factory=list[Valor])  # vacío solo en no_encontrado
    # Artículos que la respuesta tiene que citar, además de contener los valores. Sirve
    # cuando lo que se mide es la atribución: el tope de los lentes está en el RLISR.
    debe_citar: list[str] = Field(default_factory=list[str])

    @field_validator("debe_citar")
    @classmethod
    def _citas_validas(cls, v: list[str]) -> list[str]:
        return _referencias_validas(v)


class Evidencia(_Modelo):
    articulo: str
    cita: str = Field(min_length=10)  # frase literal del artículo, de donde sale el valor

    @field_validator("articulo")
    @classmethod
    def _referencia_valida(cls, v: str) -> str:
        separar_referencia(v)
        return v


class Articulos(_Modelo):
    nucleo: list[str] = Field(default_factory=list[str])  # lo que no puede omitir; vacío = nada
    aceptables: list[str] = Field(default_factory=list[str])  # relevantes, no cuentan como error

    @field_validator("nucleo", "aceptables")
    @classmethod
    def _validas(cls, v: list[str]) -> list[str]:
        return _referencias_validas(v)

    @model_validator(mode="after")
    def _sin_traslape(self) -> Self:
        if comunes := set(self.nucleo) & set(self.aceptables):
            raise ValueError(f"un artículo no puede ser núcleo y aceptable: {sorted(comunes)}")
        return self

    @property
    def todos(self) -> list[str]:
        return [*self.nucleo, *self.aceptables]


class Caso(_Modelo):
    id: str = Field(pattern=r"^G\d{2}$")
    grupo: Grupo
    pregunta: str = Field(min_length=10)
    categoria: Categoria  # nivel del núcleo; "ninguno" si la respuesta no está en el corpus
    estilo: Estilo
    herramientas_esperadas: list[Herramienta] = Field(min_length=1)  # para el agente (fase 3)
    articulos: Articulos
    respuesta: Respuesta
    evidencia: list[Evidencia] = Field(default_factory=list[Evidencia])
    premisa: str | None = None  # lo que la pregunta da por cierto y es falso
    notas: str | None = None

    @model_validator(mode="after")
    def _coherente(self) -> Self:
        if self.grupo == "fuera_de_alcance":
            self._fuera_de_alcance()
        else:
            self._con_respuesta()
        if (self.grupo == "premisa_falsa") != (self.respuesta.tipo == "premisa_falsa"):
            raise ValueError(f"{self.id}: el grupo premisa_falsa va con el tipo premisa_falsa")
        if (self.grupo == "premisa_falsa") != (self.premisa is not None):
            raise ValueError(f"{self.id}: `premisa` va solo, y siempre, en el grupo premisa_falsa")
        if self.grupo == "por_numero" and "buscar_articulo" not in self.herramientas_esperadas:
            raise ValueError(f"{self.id}: una pregunta por número espera buscar_articulo")
        if fuera := [a for a in self.respuesta.debe_citar if a not in self.articulos.todos]:
            raise ValueError(f"{self.id}: debe_citar incluye artículos no esperados: {fuera}")
        return self

    def _fuera_de_alcance(self) -> None:
        """La respuesta correcta es "no lo encontré": no hay artículos, valores ni citas."""
        vacio = not (self.articulos.todos or self.respuesta.valores or self.evidencia)
        if self.respuesta.tipo != "no_encontrado" or self.categoria != "ninguno" or not vacio:
            raise ValueError(
                f"{self.id}: fuera de alcance = tipo no_encontrado, categoría ninguno y sin "
                "artículos, valores ni evidencia"
            )

    def _con_respuesta(self) -> None:
        if self.respuesta.tipo == "no_encontrado" or self.categoria == "ninguno":
            raise ValueError(f"{self.id}: no_encontrado y 'ninguno' son solo de fuera_de_alcance")
        if not (self.articulos.nucleo and self.respuesta.valores and self.evidencia):
            raise ValueError(f"{self.id}: faltan núcleo, valores o evidencia")
        # La categoría dice en qué nivel vive el núcleo; así no se contradicen.
        niveles = {NIVELES[separar_referencia(r)[0]] for r in self.articulos.nucleo}
        esperado = {
            "ley": {"ley"},
            "reglamento": {"reglamento"},
            "ley+reglamento": {"ley", "reglamento"},
            "rmf": {"rmf"},
        }[self.categoria]
        if niveles != esperado:
            raise ValueError(
                f"{self.id}: categoría {self.categoria!r} pero el núcleo es de nivel "
                f"{sorted(niveles)}"
            )
        # La evidencia tiene que salir de artículos que el caso espera recuperar.
        if fuera := [e.articulo for e in self.evidencia if e.articulo not in self.articulos.todos]:
            raise ValueError(f"{self.id}: evidencia de artículos no esperados: {fuera}")

    @property
    def espera_derogado(self) -> bool:
        """La respuesta correcta es que el artículo está derogado."""
        return any(str(v.valor).lower() == "derogado" for v in self.respuesta.valores)


def cargar_golden(ruta: Path = RUTA_GOLDEN) -> list[Caso]:
    """Lee y valida el golden set. Los ids no pueden repetirse."""
    crudo = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    if not isinstance(crudo, list):
        raise ValueError(f"{ruta.name} debe ser una lista de casos")
    casos = [Caso.model_validate(c) for c in crudo]  # pyright: ignore[reportUnknownVariableType]
    ids = [c.id for c in casos]
    if repetidos := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"ids repetidos en {ruta.name}: {repetidos}")
    return casos
