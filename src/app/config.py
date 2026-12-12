"""Configuración leída de variables de entorno (y de `.env` en local)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Todas las llaves y URLs del proyecto. Nada de esto se escribe en el código."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Base de datos de la aplicación (Postgres + pgvector)
    database_url: str = "postgresql://rag:rag@localhost:5433/rag"
    # Tope de conexiones por proceso (Chainlit o la API), sumando consultas y memoria.
    db_conexiones: int = Field(default=5, ge=2)

    # Capa LLM. Los modelos disponibles están en app/llm/modelos.py; el proveedor se deduce
    # del modelo. Solo hace falta la llave del proveedor de los modelos que se usen.
    anthropic_api_key: SecretStr | None = None
    # Modelo por omisión (terminal, evals y el primer perfil de Chainlit). Haiku: en la
    # comparación del 2026-12-06 igualó a Sonnet con RAG (26/30) a 1/17 del costo.
    anthropic_model: str = "claude-haiku-5-5"
    openai_api_key: SecretStr | None = None
    # Razonamiento de GPT-6 Luna: "low" basta para buscar y citar; más sube tokens y espera.
    openai_reasoning_effort: Literal["none", "low", "medium", "high"] = "low"

    # Embeddings y reranking (Voyage; la llave se crea en MongoDB Atlas)
    voyage_api_key: SecretStr | None = None
    voyage_model: str = "voyage-4-large"
    voyage_rerank_model: str = "rerank-3"
    embedding_dim: int = 1024
    # Máximo de tokens que una corrida de la ingesta puede mandar a Voyage (estimado).
    # Una ingesta completa son ~690K; el tope frena un error que embeba de más.
    embedding_tope_tokens: int = 2_000_000
    rerank_candidates: int = 30  # candidatos de la búsqueda vectorial que entran al reranker
    rerank_top_k: int = 5  # los que recibe el agente

    # Chunking: un artículo que pasa de este tamaño se parte (ver app/ingest/chunks.py)
    chunk_max_tokens: int = 1000

    # Observabilidad
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "http://localhost:3000"

    # Guardarraíles del agente, por pregunta
    max_tool_calls: int = 5  # llamadas a herramientas, no vueltas del ciclo
    # Una pregunta normal cuesta ~0.003 USD y el peor caso legítimo ~0.03 con Haiku:
    # pasar de aquí es señal de un ciclo o de un contexto que crece sin control.
    tope_pregunta_usd: float = 0.05
    # Turnos anteriores (pregunta + respuesta final) que recuerda el chat de Chainlit.
    memoria_turnos: int = 6
    # Una conversación se borra a los tantos días de su última pregunta.
    conversaciones_dias: int = Field(default=30, ge=1)
    # Usuario de las trazas de la terminal (en Chainlit es quien inicia sesión).
    usuario_local: str = "local"
    # Rate limiting de Chainlit para el rol `usuario` (`admin` no tiene límites).
    limite_preguntas_hora: int = 20
    limite_usd_dia: float = 0.10
    zona_horaria: str = "America/Mexico_City"
    # Por corrida de `make eval-comparar`: el agente con Haiku gasta ~0.10 USD en las 30.
    tope_corrida_usd: float = 0.50


@lru_cache
def get_settings() -> Settings:
    """Una sola instancia por proceso."""
    return Settings()
