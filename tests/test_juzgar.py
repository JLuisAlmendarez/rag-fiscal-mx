"""DeepEval con el juez sobre `llm/`, sin red: las métricas reales con un LLM falso."""

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field

import pytest
from pydantic import BaseModel

from app.agente.grafo import Estado
from app.agente.prompt import DISCLAIMER
from app.llm import (
    Evento,
    Herramienta,
    LlamadaHerramienta,
    Mensaje,
    Respuesta,
    ResultadoHerramienta,
    Texto,
    Uso,
)
from app.observabilidad import Observador
from evals.golden import cargar_golden
from evals.juez import JuezClaude, extraer_json, herramienta_de, normalizar_argumentos
from evals.juzgar import (
    EXCLUIDOS,
    Fila,
    Recursos,
    contexto_leido,
    juzgar,
    juzgar_caso,
    resumen,
    sin_aviso,
)

COSTO_JUEZ = 0.0005


def _datos(veredicto: str) -> dict[str, object]:
    """Argumentos que sirven para todos los esquemas de faithfulness y answer relevancy:
    pydantic ignora las claves que sobran."""
    return {
        "truths": ["El aguinaldo está exento hasta 30 días de salario mínimo."],
        "claims": ["El aguinaldo está exento hasta 30 días de salario mínimo."],
        "statements": ["El aguinaldo está exento hasta 30 días de salario mínimo."],
        "verdicts": [{"verdict": veredicto, "reason": "según LISR 93"}],
        "reason": "Todo se apoya en LISR 93." if veredicto == "yes" else "Inventa un monto.",
    }


@dataclass
class LLMJuezFalso:
    """Contesta llamando a `responder` si se la ofrecen; si no (o si `en_texto`), en texto."""

    datos: dict[str, object]
    en_texto: str | None = None
    modelo: str = "claude-haiku-5-5"
    prompts: list[str] = field(default_factory=lambda: [])
    herramientas: list[str] = field(default_factory=lambda: [])

    async def chat(
        self,
        *,
        sistema: str,
        mensajes: Sequence[Mensaje],
        herramientas: Sequence[Herramienta] = (),
        **_: object,
    ) -> Respuesta:
        prompt = "".join(b.texto for b in mensajes[-1].bloques if isinstance(b, Texto))
        self.prompts.append(prompt)
        self.herramientas += [h.nombre for h in herramientas]
        bloques: tuple[Texto | LlamadaHerramienta, ...]
        if herramientas and self.en_texto is None:
            bloques = (LlamadaHerramienta("j1", herramientas[0].nombre, self.datos),)
        else:
            bloques = (Texto(self.en_texto or json.dumps(self.datos, ensure_ascii=False)),)
        mensaje = Mensaje("asistente", bloques)
        return Respuesta(mensaje, "fin", Uso(entrada=100, salida=20), COSTO_JUEZ, self.modelo)

    async def chat_stream(self, **_: object) -> AsyncIterator[Evento]:  # pragma: no cover
        raise NotImplementedError
        yield


def _juez(veredicto: str = "yes") -> tuple[JuezClaude, LLMJuezFalso]:
    llm = LLMJuezFalso(_datos(veredicto))
    return JuezClaude(llm), llm


# --- El adaptador ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("texto", "json_"),
    [
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('Claro:\n```\n{"a": 1}\n```\nListo.', '{"a": 1}'),
        ('Aquí va: {"a": 1}', '{"a": 1}'),
        ('["x"]', '["x"]'),
        ("sin json", "sin json"),
    ],
)
def test_extraer_json(texto: str, json_: str) -> None:
    assert extraer_json(texto) == json_


class Esquema(BaseModel):
    truths: list[str]


def test_con_esquema_contesta_con_la_herramienta() -> None:
    juez, llm = _juez()
    resultado = asyncio.run(juez.a_generate("¿verdades?", Esquema))
    assert isinstance(resultado, Esquema)
    assert resultado.truths
    assert llm.herramientas == ["responder"]
    assert "herramienta `responder`" in llm.prompts[0]
    assert juez.fallos == []


def test_sin_esquema_contesta_en_texto_y_cuenta_el_costo() -> None:
    juez, llm = _juez()
    assert asyncio.run(juez.a_generate("texto libre")) == json.dumps(llm.datos, ensure_ascii=False)
    assert llm.herramientas == []
    assert (juez.llamadas, juez.costo_usd) == (1, pytest.approx(COSTO_JUEZ))


def test_respaldo_en_texto_si_no_llama_a_la_herramienta() -> None:
    llm = LLMJuezFalso({}, en_texto='Listo:\n```json\n{"truths": ["a"]}\n```')
    juez = JuezClaude(llm)
    assert asyncio.run(juez.a_generate("¿verdades?", Esquema)) == Esquema(truths=["a"])


def test_lo_que_no_se_puede_leer_queda_en_fallos() -> None:
    # Una cita de la ley con comillas sin escapar: JSON roto.
    roto = '{"truths": ["dice "exento" la ley"]}'
    juez = JuezClaude(LLMJuezFalso({}, en_texto=roto))
    assert asyncio.run(juez.a_generate("¿verdades?", Esquema)) == roto
    assert juez.fallos
    assert "exento" in juez.fallos[0]


def test_la_herramienta_lleva_el_esquema_de_deepeval() -> None:
    h = herramienta_de(Esquema)
    assert h.nombre == "responder"
    assert h.esquema["properties"] == {
        "truths": {"items": {"type": "string"}, "title": "Truths", "type": "array"}
    }


CASO = next(c for c in cargar_golden() if c.id == "G04")


def agente_falso(contexto: bool = True):
    async def agente(pregunta: str) -> Estado:
        mensajes = [Mensaje.usuario(pregunta)]
        if contexto:
            llamada = LlamadaHerramienta("t1", "buscar", {"consulta": "aguinaldo"})
            mensajes += [
                Mensaje("asistente", (llamada,)),
                Mensaje.resultados(
                    [
                        ResultadoHerramienta("t1", "[LISR 93] (ley) … 30 días de salario mínimo …"),
                        ResultadoHerramienta("t2", "Voyage no respondió", es_error=True),
                    ]
                ),
            ]
        final = f"Hasta 30 días de salario mínimo (LISR 93).\n\n{DISCLAIMER}"
        mensajes.append(Mensaje("asistente", (Texto(final),)))
        return {
            "mensajes": mensajes,
            "llamadas": 1 if contexto else 0,
            "costo_usd": 0.002,
            "uso": Uso(),
            "cierre": None,
        }

    return agente


def test_juzgar_un_caso_con_las_metricas_reales() -> None:
    juez, llm = _juez("yes")
    fila = asyncio.run(juzgar_caso(CASO, Recursos(agente_falso(), juez, Observador()), "s"))
    assert fila.error == ""
    assert fila.faithfulness == pytest.approx(1.0)
    assert fila.relevancia == pytest.approx(1.0)
    assert fila.faithfulness_razon
    assert fila.fragmentos == 1  # el resultado con error no cuenta como contexto
    assert DISCLAIMER not in fila.respuesta  # el aviso no se juzga
    assert fila.costo_agente_usd == 0.002
    assert fila.costo_juez_usd == pytest.approx(len(llm.prompts) * COSTO_JUEZ)
    # El contexto que se le pasó al juez es lo que leyó el agente.
    assert any("30 días de salario mínimo" in p and "[LISR 93]" in p for p in llm.prompts)


def test_un_veredicto_negativo_baja_el_score() -> None:
    juez, _ = _juez("no")
    fila = asyncio.run(juzgar_caso(CASO, Recursos(agente_falso(), juez, Observador()), "s"))
    assert fila.faithfulness == pytest.approx(0.0)
    assert "Faithfulness bajo" in resumen([fila])
    assert "G04 0.00" in resumen([fila])


def test_sin_herramientas_no_hay_faithfulness() -> None:
    juez, _ = _juez()
    agente = agente_falso(contexto=False)
    fila = asyncio.run(juzgar_caso(CASO, Recursos(agente, juez, Observador()), "s"))
    assert fila.faithfulness is None
    assert fila.relevancia == pytest.approx(1.0)


def test_un_caso_que_falla_no_detiene_la_corrida() -> None:
    async def roto(pregunta: str) -> Estado:
        raise RuntimeError("se cayó")

    juez, _ = _juez()
    casos = [CASO, CASO]
    filas, detenida = asyncio.run(juzgar(casos, Recursos(roto, juez, Observador()), tope_usd=1.0))
    assert not detenida
    assert [f.error for f in filas] == ["RuntimeError: se cayó"] * 2


def test_el_tope_detiene_la_corrida() -> None:
    juez, _ = _juez()
    casos = [CASO] * 5
    filas, detenida = asyncio.run(
        juzgar(casos, Recursos(agente_falso(), juez, Observador()), tope_usd=0.001)
    )
    assert detenida
    assert len(filas) == 1  # el primero ya pasó el tope: no empieza el segundo


def test_excluye_fuera_de_alcance() -> None:
    assert {"fuera_de_alcance"} == EXCLUIDOS
    assert any(c.grupo == "fuera_de_alcance" for c in cargar_golden())


def test_helpers() -> None:
    assert sin_aviso(f"Respuesta.\n\n{DISCLAIMER}") == "Respuesta."
    mensajes = [
        Mensaje.resultados([ResultadoHerramienta("1", "a"), ResultadoHerramienta("2", "b", True)])
    ]
    assert contexto_leido(mensajes) == ["a"]
    assert "Gasto: agente 0.0000 + juez 0.0000" in resumen([Fila("G01", "ambigua")])


def test_el_error_muestra_lo_que_contesto_el_juez() -> None:
    # El juez contesta en texto con JSON roto: DeepEval falla y el error dice por qué.
    juez = JuezClaude(LLMJuezFalso({}, en_texto='{"claims": ["dice "exento""]}'))
    fila = asyncio.run(juzgar_caso(CASO, Recursos(agente_falso(), juez, Observador()), "s"))
    assert "respuesta del juez" in fila.error
    assert "exento" in fila.error


@pytest.mark.parametrize(
    ("argumentos", "esperado"),
    [
        # La lista anidada llega como texto JSON: se decodifica.
        (
            {"verdicts": '[{"verdict": "yes", "reason": null}]'},
            {"verdicts": [{"verdict": "yes", "reason": None}]},
        ),
        # Todo envuelto en una clave ajena: se desenvuelve.
        ({"input": {"truths": ["a"]}}, {"input": {"truths": ["a"]}, "truths": ["a"]}),
        # Un texto que solo empieza con corchete no se toca si no es JSON.
        ({"reason": "[sic] dice la ley"}, {"reason": "[sic] dice la ley"}),
        ({"truths": ["a"]}, {"truths": ["a"]}),
    ],
)
def test_normalizar_argumentos(argumentos: dict[str, object], esperado: dict[str, object]) -> None:
    assert normalizar_argumentos(argumentos) == esperado


def test_verdicts_como_texto_pasan_las_metricas_reales() -> None:
    datos = _datos("yes")
    datos["verdicts"] = json.dumps(datos["verdicts"])  # como lo manda Claude a veces
    juez = JuezClaude(LLMJuezFalso(datos))
    fila = asyncio.run(juzgar_caso(CASO, Recursos(agente_falso(), juez, Observador()), "s"))
    assert fila.error == ""
    assert fila.faithfulness == pytest.approx(1.0)
    assert juez.fallos == []


def test_argumentos_invalidos_quedan_en_fallos_con_el_motivo() -> None:
    juez = JuezClaude(LLMJuezFalso({"truths": 5}))
    asyncio.run(juez.a_generate("¿verdades?", Esquema))
    assert len(juez.fallos) == 1
    assert "motivo=fin" in juez.fallos[0]
    assert 'argumentos {"truths": 5}' in juez.fallos[0]


def test_una_respuesta_cortada_deja_el_motivo_en_fallos() -> None:
    # Como en la corrida real: sin herramienta y sin texto, cortada por max_tokens.
    @dataclass
    class Cortado(LLMJuezFalso):
        async def chat(self, **kwargs: object) -> Respuesta:  # type: ignore[override]
            mensaje = Mensaje("asistente", ())
            return Respuesta(mensaje, "tope_tokens", Uso(salida=16000), COSTO_JUEZ, self.modelo)

    juez = JuezClaude(Cortado({}))
    asyncio.run(juez.a_generate("¿verdades?", Esquema))
    assert juez.fallos == ["[motivo=tope_tokens, salida=16000 tokens, bloques=nada] texto: ''"]


def test_el_juez_tiene_margen_de_tokens() -> None:
    juez, _ = _juez()
    assert juez._max_tokens >= 16_000  # pyright: ignore[reportPrivateUsage]
