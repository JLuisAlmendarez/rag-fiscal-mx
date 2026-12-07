"""El juez de DeepEval: Claude (Haiku por omisión) a través de nuestra capa `llm/`.

Lo usa `make eval-comparar ARGS="--juez"`: además de si acierta, mide si cada modo inventa
(faithfulness) y si se queda en la pregunta (answer relevancy).

DeepEval trae sus propios clientes de OpenAI y otros proveedores; este adaptador hace que
use el mismo `ClienteLLM` del agente. Así el juez se paga con la misma llave, el costo se
calcula con `llm/precios.py` y se suma al tope de la corrida.

Cuando DeepEval pide una respuesta con esquema (casi siempre), el juez no contesta en
texto: llama a una herramienta `responder` cuyo `input_schema` es ese esquema. La API
de Anthropic garantiza que los argumentos son JSON válido; pedir "responde solo JSON"
en texto fallaba con citas de la ley que traen comillas sin escapar. Si el modelo no
llama a la herramienta, queda el texto como respaldo, y lo que no se pudo leer se guarda
en `fallos` para diagnosticar.
"""

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.metrics.base_metric import BaseMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.test_case.llm_test_case import RetrievedContextData
from pydantic import BaseModel, ValidationError

from app.agente.prompt import DISCLAIMER
from app.llm import ClienteLLM, Herramienta, Mensaje, ResultadoHerramienta

SISTEMA_JUEZ = """\
Eres un evaluador estricto de respuestas sobre leyes fiscales mexicanas. Sigue al pie de la \
letra lo que pide cada instrucción. Cuando tengas la herramienta `responder`, entrega el \
resultado llamándola y no escribas nada más. Los textos libres (razones, afirmaciones) \
van en español; los valores fijos del esquema ("yes", "no", "borderline") van tal \
cual, en inglés."""

NOMBRE_HERRAMIENTA = "responder"
_BLOQUE_JSON = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extraer_json(texto: str) -> str:
    """El JSON de la respuesta, sin cercas de markdown ni texto alrededor."""
    if bloque := _BLOQUE_JSON.search(texto):
        return bloque.group(1).strip()
    inicio = min((i for i in (texto.find("{"), texto.find("[")) if i >= 0), default=-1)
    return texto[inicio:].strip() if inicio >= 0 else texto.strip()


def _decodificar(valor: object) -> object:
    """Un texto que es JSON de una lista u objeto, decodificado; lo demás, tal cual."""
    if isinstance(valor, str) and valor.strip()[:1] in {"[", "{"}:
        try:
            return json.loads(valor)
        except json.JSONDecodeError:
            return valor
    return valor


def normalizar_argumentos(argumentos: Mapping[str, object]) -> dict[str, object]:
    """Corrige lo que a veces manda Claude en esquemas anidados.

    - Una lista u objeto anidado como texto JSON (`"verdicts": "[{...}]"`): se decodifica.
    - Todo el resultado envuelto en una sola clave que no es del esquema
      (`{"input": {...}}`): se desenvuelve (lo valida el esquema después).
    """
    salida: dict[str, object] = {clave: _decodificar(valor) for clave, valor in argumentos.items()}
    if len(salida) == 1:
        (unico,) = salida.values()
        if isinstance(unico, dict):
            anidado = cast("dict[str, object]", unico)
            return {**salida, **anidado}
    return salida


def herramienta_de(schema: type[BaseModel]) -> Herramienta:
    return Herramienta(
        nombre=NOMBRE_HERRAMIENTA,
        descripcion="Entrega el resultado de la evaluación con exactamente este esquema.",
        esquema=schema.model_json_schema(),
    )


class JuezClaude(DeepEvalBaseLLM):
    """`DeepEvalBaseLLM` sobre un `ClienteLLM`. Acumula el costo de todo lo que juzga."""

    # Holgado a propósito: si el modelo razona antes de contestar o la lista de verdades
    # sale larga, un límite corto corta la respuesta y DeepEval recibe JSON incompleto.
    # No cuesta más si no se usa, y el tope de la corrida sigue protegiendo.
    def __init__(self, llm: ClienteLLM, max_tokens: int = 16_000) -> None:
        self._llm = llm
        self._max_tokens = max_tokens
        self.costo_usd = 0.0
        self.llamadas = 0
        self.fallos: list[str] = []  # respuestas que no cumplieron el esquema (recortadas)
        super().__init__(llm.modelo)  # pyright: ignore[reportUnknownMemberType]

    def load_model(self, *args: Any, **kwargs: Any) -> "JuezClaude":
        return self

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return f"{self._llm.modelo} (vía llm/)"

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        herramientas = [herramienta_de(schema)] if schema is not None else []
        if schema is not None:
            prompt += f"\n\nEntrega el resultado llamando a la herramienta `{NOMBRE_HERRAMIENTA}`."
        r = await self._llm.chat(
            sistema=SISTEMA_JUEZ,
            mensajes=[Mensaje.usuario(prompt)],
            herramientas=herramientas,
            max_tokens=self._max_tokens,
        )
        self.costo_usd += r.costo_usd
        self.llamadas += 1
        if schema is None:
            return r.texto
        # Para el diagnóstico de cualquier fallo: por qué paró y cuánto escribió.
        tipos = ",".join(type(b).__name__ for b in r.mensaje.bloques) or "nada"
        detalle = f"[motivo={r.motivo}, salida={r.uso.salida} tokens, bloques={tipos}]"

        for llamada in r.llamadas:
            if llamada.nombre == NOMBRE_HERRAMIENTA:
                argumentos = normalizar_argumentos(llamada.argumentos)
                try:
                    return schema.model_validate(argumentos)
                except ValidationError as e:
                    crudo = json.dumps(dict(llamada.argumentos), ensure_ascii=False)[:300]
                    self.fallos.append(f"{detalle} argumentos {crudo} → {e.errors()[0]['msg']}")
        # Respaldo: no llamó a la herramienta (o sus argumentos no cumplen el esquema).
        crudo = extraer_json(r.texto)
        try:
            return schema.model_validate_json(crudo)
        except ValidationError:
            if not r.llamadas:  # ni herramienta válida ni texto que sirva
                self.fallos.append(f"{detalle} texto: {r.texto[:400]!r}")
            return crudo  # DeepEval lo intenta con su propio lector de JSON

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        """Versión síncrona. Las métricas se corren con `a_measure`, así que casi no se usa."""
        return asyncio.run(self.a_generate(prompt, schema))


# --- Juzgar una respuesta ------------------------------------------------------------

UMBRAL_FAITHFULNESS = 0.8  # provisionales: se fijan en la medición final
UMBRAL_RELEVANCIA = 0.7
LIMITE_VERDADES = 40  # afirmaciones que el juez extrae del contexto: acota su costo
# Ahí lo correcto es "no lo encontré" y ninguna de las dos métricas lo mide bien
# (eso ya lo califica eval-comparar con `valores` vacío).
EXCLUIDOS = frozenset({"fuera_de_alcance"})

_BLOQUE_EVAL = re.compile(r"```json.*?```", re.S)


@dataclass
class Juicio:
    faithfulness: float | None = None
    faithfulness_razon: str = ""
    relevancia: float | None = None
    relevancia_razon: str = ""
    costo_usd: float = 0.0
    error: str = ""


def para_juzgar(respuesta: str) -> str:
    """Lo que lee el usuario: sin el bloque JSON de la eval ni el aviso legal (que es
    obligatorio y no contesta nada: bajaría la relevancia de todas por igual)."""
    return _BLOQUE_EVAL.sub("", respuesta).replace(DISCLAIMER, "").strip()


def contexto_leido(mensajes: Sequence[Mensaje]) -> list[str]:
    """Lo que le devolvieron las herramientas al agente (sin errores): contra eso se mide."""
    return [
        b.contenido
        for m in mensajes
        for b in m.bloques
        if isinstance(b, ResultadoHerramienta) and not b.es_error
    ]


def metricas(juez: JuezClaude) -> tuple[BaseMetric, BaseMetric]:
    faithfulness = FaithfulnessMetric(
        threshold=UMBRAL_FAITHFULNESS,
        model=juez,
        include_reason=True,
        truths_extraction_limit=LIMITE_VERDADES,
    )
    relevancia = AnswerRelevancyMetric(threshold=UMBRAL_RELEVANCIA, model=juez, include_reason=True)
    return faithfulness, relevancia


async def _medir(metrica: BaseMetric, caso: LLMTestCase) -> tuple[float | None, str]:
    await metrica.a_measure(caso, _show_indicator=False)  # pyright: ignore[reportUnknownMemberType]
    return metrica.score, metrica.reason or ""


async def juzgar(
    juez: JuezClaude, pregunta: str, respuesta: str, contexto: Sequence[str]
) -> Juicio:
    """Faithfulness (si hay contexto) y answer relevancy de una respuesta.

    - Faithfulness: qué fracción de las afirmaciones se apoya en `contexto` (lo que leyó
      quien contestó). Mide si inventa. Sin contexto queda en None.
    - Answer relevancy: qué fracción de la respuesta contesta la pregunta.

    Un fallo no se propaga: queda en `error`, con lo que contestó el juez si no se pudo leer.
    """
    juicio = Juicio()
    costo_antes, fallos_antes = juez.costo_usd, len(juez.fallos)
    texto = para_juzgar(respuesta)
    prueba = LLMTestCase(
        input=pregunta,
        actual_output=texto,
        retrieval_context=cast("list[str | RetrievedContextData]", list(contexto)),
    )
    faithfulness, relevancia = metricas(juez)
    try:
        if contexto:
            juicio.faithfulness, juicio.faithfulness_razon = await _medir(faithfulness, prueba)
        juicio.relevancia, juicio.relevancia_razon = await _medir(relevancia, prueba)
    except Exception as e:  # un caso que falla no detiene la corrida
        juicio.error = f"{type(e).__name__}: {e}"
        if fallos := juez.fallos[fallos_antes:]:
            juicio.error += " | respuesta del juez: " + " || ".join(f[:300] for f in fallos)
    juicio.costo_usd = round(juez.costo_usd - costo_antes, 6)
    return juicio
