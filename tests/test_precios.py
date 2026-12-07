"""Costo en dólares de una llamada a partir de sus tokens."""

import pytest
from pydantic_settings import SettingsConfigDict

from app.config import Settings
from app.llm import ConfiguracionLLMError, Uso, costo_usd, es_prompt_largo
from app.llm.precios import PRECIOS, ModeloSinPrecioError

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
M = 1_000_000


@pytest.mark.parametrize(
    ("uso", "esperado"),
    [
        (Uso(entrada=100_000), 0.01),
        (Uso(entrada=10, salida=M), 0.50 + 10 * 0.10 / M),
        (Uso(cache_escritura=100_000), 0.0125),
        (Uso(cache_lectura=100_000), 0.001),
        (
            Uso(entrada=2_000, cache_lectura=9_000, salida=600),
            (2_000 * 0.10 + 9_000 * 0.01 + 600 * 0.50) / M,
        ),
    ],
)
def test_haiku(uso: Uso, esperado: float) -> None:
    assert costo_usd(HAIKU, uso) == pytest.approx(esperado)


def test_leer_de_cache_cuesta_la_decima_parte() -> None:
    assert costo_usd(HAIKU, Uso(cache_lectura=50_000)) == pytest.approx(
        costo_usd(HAIKU, Uso(entrada=50_000)) / 10
    )


def test_haiku_cambia_de_tarifa_despues_de_100k() -> None:
    en_el_umbral = Uso(entrada=100_000)
    arriba = Uso(entrada=100_001)

    assert not es_prompt_largo(HAIKU, en_el_umbral)
    assert es_prompt_largo(HAIKU, arriba)
    assert costo_usd(HAIKU, en_el_umbral) == pytest.approx(0.01)
    assert costo_usd(HAIKU, arriba) == pytest.approx(100_001 * 0.50 / M)  # 5x, todo el prompt


def test_la_cache_cuenta_para_el_umbral() -> None:
    uso = Uso(entrada=10, cache_lectura=100_000, salida=100)
    assert es_prompt_largo(HAIKU, uso)
    assert costo_usd(HAIKU, uso) == pytest.approx((10 * 0.50 + 100_000 * 0.05 + 100 * 2.50) / M)


def test_sonnet_no_tiene_tarifa_por_tamano() -> None:
    assert not es_prompt_largo(SONNET, Uso(entrada=500_000))
    assert costo_usd(SONNET, Uso(entrada=500_000, salida=1_000)) == pytest.approx(1.01)


def test_sonnet_cuesta_20_veces_haiku() -> None:
    uso = Uso(entrada=4_000, salida=600)
    assert costo_usd(SONNET, uso) == pytest.approx(20 * costo_usd(HAIKU, uso))


def test_modelo_desconocido_detiene() -> None:
    with pytest.raises(ModeloSinPrecioError, match="claude-otro"):
        costo_usd("claude-otro", Uso(entrada=1))
    assert issubclass(ModeloSinPrecioError, ConfiguracionLLMError)


class SettingsSinArchivo(Settings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")


def test_el_modelo_por_omision_tiene_precio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    assert SettingsSinArchivo().anthropic_model in PRECIOS


def test_uso_se_suma_y_mide_el_prompt() -> None:
    total = Uso(1, 2, 3, 4) + Uso(10, 20, 30, 40)
    assert total == Uso(11, 22, 33, 44)
    assert total.prompt == 11 + 22 + 33
