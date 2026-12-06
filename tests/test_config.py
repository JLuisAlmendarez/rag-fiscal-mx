"""El modelo por omisión es Haiku, y una variable de entorno lo cambia."""

import pytest
from pydantic_settings import SettingsConfigDict

from app.config import Settings


class SettingsSinArchivo(Settings):
    """Igual que Settings, pero sin leer `.env`: un `.env` local con otro modelo no cuenta."""

    model_config = SettingsConfigDict(env_file=None, extra="ignore")


def test_el_modelo_por_omision_es_haiku(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    assert SettingsSinArchivo().anthropic_model == "claude-haiku-5-5"


def test_la_variable_de_entorno_cambia_el_modelo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    assert SettingsSinArchivo().anthropic_model == "claude-sonnet-5-5"
