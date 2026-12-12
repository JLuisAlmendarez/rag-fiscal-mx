"""Lo que comparten las corridas de evaluación: errores, llaves, CSV y búsqueda con Voyage."""

import csv
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, Self

import psycopg
import voyageai.error
from pydantic import SecretStr

from app.busqueda import Reordenador, Resultado, buscar_vector

# En la nube apunta al bucket de datos (infra/app/jobs.tf).
RESULTADOS = Path(
    os.environ.get("RESULTADOS_DIR") or Path(__file__).resolve().parents[2] / "resultados"
)

type Conexion = psycopg.Connection[tuple[object, ...]]


class ErrorExternoError(Exception):
    """Falló una API (Claude o Voyage): el caso se registra con error y se sigue."""


class ConfiguracionError(Exception):
    """Llave inválida o modelo inexistente: fallarían todos los casos, así que se detiene."""


def llave(secreto: SecretStr | None) -> str | None:
    """La llave, o None si falta o quedó vacía en el .env (`ANTHROPIC_API_KEY=`)."""
    if secreto is None or not secreto.get_secret_value().strip():
        return None
    return secreto.get_secret_value().strip()


class EscritorCsv:
    """Escribe cada fila en cuanto termina: si la corrida se cae, lo ya pagado no se pierde."""

    def __init__(self, ruta: Path, campos: Sequence[str]) -> None:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        self.ruta = ruta
        self.filas = 0
        self._archivo = ruta.open("w", encoding="utf-8", newline="")
        self._escritor = csv.DictWriter(self._archivo, fieldnames=list(campos))
        self._escritor.writeheader()

    def escribir(self, fila: Mapping[str, object]) -> None:
        self._escritor.writerow(fila)
        self._archivo.flush()  # a disco ya, no al cerrar
        self.filas += 1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._archivo.close()


class EmbedderConsulta(Protocol):
    def embeber_consulta(self, texto: str) -> list[float]: ...


class BusquedaVoyage:
    """Vector de la pregunta + búsqueda en Postgres + reranker, con los errores traducidos.

    Una llave rechazada es `ConfiguracionError` (detiene la corrida); cualquier otro fallo
    de Voyage es `ErrorExternoError` (ese caso queda con error y la corrida sigue).
    """

    def __init__(self, conn: Conexion, embedder: EmbedderConsulta, reranker: Reordenador) -> None:
        self._conn = conn
        self._embedder = embedder
        self._reranker = reranker

    def candidatos(self, pregunta: str, n: int) -> list[Resultado]:
        """Los n chunks más parecidos según el vector."""
        try:
            vector = self._embedder.embeber_consulta(pregunta)
        except voyageai.error.AuthenticationError as e:
            raise ConfiguracionError(f"Voyage rechazó la llave: {e}") from e
        except voyageai.error.VoyageError as e:
            raise ErrorExternoError(f"Voyage: {e}") from e
        return buscar_vector(self._conn, vector, n)

    def reordenar(self, pregunta: str, resultados: Sequence[Resultado], k: int) -> list[Resultado]:
        """Los k más relevantes de `resultados` según el reranker."""
        try:
            return self._reranker.reordenar(pregunta, resultados, k)
        except voyageai.error.AuthenticationError as e:
            raise ConfiguracionError(f"Voyage rechazó la llave: {e}") from e
        except voyageai.error.VoyageError as e:
            raise ErrorExternoError(f"Voyage (rerank): {e}") from e
