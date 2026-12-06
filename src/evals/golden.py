"""El golden set: preguntas con respuesta verificable, amarradas al texto del corpus.

Cada caso dice qué artículos debe recuperar la búsqueda (`articulos`), qué valor debe
contener la respuesta (`respuesta`) y de qué frase literal del corpus sale ese valor
(`evidencia`). El test `tests/test_golden.py` comprueba contra los PDFs que los artículos
existen, que no están derogados y que cada cita aparece en su artículo.
"""

import re
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ingest.articulos import normalizar_articulo
from app.ingest.chunks import NIVELES

RUTA_GOLDEN = Path(__file__).resolve().parent / "golden.yaml"

type Categoria = Literal["ley", "reglamento", "ley+reglamento", "por_numero"]
type Estilo = Literal["precisa", "coloquial"]
type TipoRespuesta = Literal["dato", "umbral", "calculo", "atribucion"]

# "LISR 151", "RLIVA 10-A", "CFF 17-H Bis": clave del ordenamiento + identificador canónico.
_REFERENCIA = re.compile(r"^(?P<clave>[A-Z]+) (?P<articulo>\S.*)$")


def separar_referencia(referencia: str) -> tuple[str, str]:
    """'LISR 151' -> ('LISR', '151'). Exige la forma canónica que usa la tabla chunks."""
    m = _REFERENCIA.match(referencia)
    if m is None or m["clave"] not in NIVELES:
        raise ValueError(f"referencia inválida: {referencia!r} (se espera 'CLAVE artículo')")
    if normalizar_articulo(m["articulo"]) != m["articulo"]:
        raise ValueError(
            f"{referencia!r} no está en forma canónica: "
            f"usa {m['clave']} {normalizar_articulo(m['articulo'])}"
        )
    return m["clave"], m["articulo"]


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
    valores: list[Valor] = Field(min_length=1)


class Evidencia(_Modelo):
    articulo: str
    cita: str = Field(min_length=10)  # frase literal del artículo, de donde sale el valor

    @field_validator("articulo")
    @classmethod
    def _referencia_valida(cls, v: str) -> str:
        separar_referencia(v)
        return v


class Articulos(_Modelo):
    nucleo: list[str] = Field(min_length=1)  # lo que una buena respuesta no puede omitir
    aceptables: list[str] = Field(default_factory=list[str])  # relevantes, no cuentan como error

    @field_validator("nucleo", "aceptables")
    @classmethod
    def _referencias_validas(cls, v: list[str]) -> list[str]:
        for referencia in v:
            separar_referencia(referencia)
        if len(set(v)) != len(v):
            raise ValueError(f"artículos repetidos: {v}")
        return v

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
    pregunta: str = Field(min_length=10)
    categoria: Categoria
    estilo: Estilo
    articulos: Articulos
    respuesta: Respuesta
    evidencia: list[Evidencia] = Field(min_length=1)
    notas: str | None = None

    @model_validator(mode="after")
    def _coherente(self) -> Self:
        # La categoría dice en qué nivel vive el núcleo; así no se contradicen.
        if self.categoria != "por_numero":
            niveles = {NIVELES[separar_referencia(r)[0]] for r in self.articulos.nucleo}
            esperado = {
                "ley": {"ley"},
                "reglamento": {"reglamento"},
                "ley+reglamento": {"ley", "reglamento"},
            }[self.categoria]
            if niveles != esperado:
                raise ValueError(
                    f"{self.id}: categoría {self.categoria!r} pero el núcleo es de nivel "
                    f"{sorted(niveles)}"
                )
        # La evidencia tiene que salir de artículos que el caso espera recuperar.
        fuera = [e.articulo for e in self.evidencia if e.articulo not in self.articulos.todos]
        if fuera:
            raise ValueError(f"{self.id}: evidencia de artículos no esperados: {fuera}")
        return self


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
