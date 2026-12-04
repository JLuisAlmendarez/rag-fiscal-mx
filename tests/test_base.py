"""Tests de la fase 0: configuración, URL de migraciones y generación de .env."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from app.config import Settings
from app.migrate import MIGRATIONS_DIR, yoyo_url

ROOT = Path(__file__).resolve().parents[1]


def load_init_env() -> ModuleType:
    spec = importlib.util.spec_from_file_location("init_env", ROOT / "scripts" / "init_env.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("url", "esperado"),
    [
        ("postgresql://u:p@h:5432/d", "postgresql+psycopg://u:p@h:5432/d"),
        ("postgres://u:p@h/d", "postgresql+psycopg://u:p@h/d"),
        ("postgresql+psycopg://u@h/d", "postgresql+psycopg://u@h/d"),
    ],
)
def test_yoyo_url(url: str, esperado: str) -> None:
    assert yoyo_url(url) == esperado


def test_hay_migracion_inicial() -> None:
    assert (MIGRATIONS_DIR / "001_init.sql").is_file()


def test_settings_lee_entorno(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://x@y/z")
    monkeypatch.setenv("MAX_TOOL_CALLS", "3")
    s = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]
    assert s.database_url == "postgresql://x@y/z"
    assert s.max_tool_calls == 3
    assert s.embedding_dim == 1024

    assert s.voyage_model == "voyage-4-large"
    assert s.voyage_rerank_model == "rerank-3"


def test_init_env_genera_secretos_y_expande() -> None:
    mod = load_init_env()
    lineas = [mod.fill(x) for x in ["A=GENERAR", "K=GENERAR_HEX64", "# C=GENERAR", "X=fijo"]]
    assert lineas[0] != "A=GENERAR"
    assert len(lineas[1].split("=", 1)[1]) == 64
    assert lineas[2] == "# C=GENERAR"
    assert lineas[3] == "X=fijo"
    assert mod.expand(["P=abc", "URL=pg://u:${P}@h"]) == ["P=abc", "URL=pg://u:abc@h"]
