"""Aplica las migraciones SQL de `migrations/` con yoyo y crea las tablas de la memoria
(las de LangGraph, que trae sus propias migraciones).

Uso: `uv run python -m app.migrate` (usa DATABASE_URL).
"""

from pathlib import Path

from yoyo import get_backend, read_migrations  # pyright: ignore[reportUnknownVariableType]

from app.agente.memoria import crear_tablas
from app.config import get_settings

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def yoyo_url(database_url: str) -> str:
    """yoyo usa el esquema `postgresql+psycopg://` para psycopg 3."""
    for prefix in ("postgresql://", "postgres://"):
        if database_url.startswith(prefix):
            return "postgresql+psycopg://" + database_url.removeprefix(prefix)
    return database_url


def main() -> None:
    backend = get_backend(yoyo_url(get_settings().database_url))  # pyright: ignore[reportUnknownVariableType]
    migrations = read_migrations(str(MIGRATIONS_DIR))  # pyright: ignore[reportUnknownVariableType]
    with backend.lock():  # pyright: ignore[reportUnknownMemberType]
        pending = backend.to_apply(migrations)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        backend.apply_migrations(pending)  # pyright: ignore[reportUnknownMemberType]
    crear_tablas(get_settings().database_url)
    print(f"Migraciones aplicadas: {len(pending)}")  # pyright: ignore[reportUnknownArgumentType]


if __name__ == "__main__":
    main()
