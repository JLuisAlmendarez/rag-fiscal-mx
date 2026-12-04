# rag-fiscal-mx

RAG agéntico sobre el CFF, la LISR y la LIVA y sus tres reglamentos. El agente sigue las
referencias de reglamento a ley y responde distinguiendo qué dice cada nivel.

Estado: **fase 0** (base del proyecto).

## Requisitos

- [uv](https://docs.astral.sh/uv/) y Python 3.13
- Docker con Compose v2 (Langfuse pide unos 4 GB de RAM libres)

## Arranque local

```bash
uv sync                                  # entorno + herramientas de desarrollo
uv run pre-commit install                # ruff antes de cada commit
uv run python scripts/init_env.py        # crea .env con secretos aleatorios
# edita .env: ANTHROPIC_API_KEY y VOYAGE_API_KEY (esta última se crea en MongoDB Atlas)

docker compose up -d                     # Postgres de la app + Langfuse
docker compose run --rm migrate          # aplica migrations/ (o: uv run python -m app.migrate)
```

- Postgres de la app: `localhost:5433` (usuario `rag`, base `rag`)
- Langfuse: <http://localhost:3000>, con el usuario `LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD`
  del `.env`. El proyecto y sus llaves se crean solos en el primer arranque.

## Calidad

```bash
uv run ruff check . && uv run ruff format --check .
uv run pyright                           # modo strict
uv run pytest                            # unit tests
uv run pytest -m integration             # contra Postgres real (Docker vía testcontainers)
TEST_DATABASE_URL=postgresql://... uv run pytest -m integration   # o contra un Postgres vacío propio
```

CI (GitHub Actions) corre ruff, Pyright y los unit tests en cada push y PR, y después los de
integración. Para bloquear merges, activa la protección de rama en `main` exigiendo el check `CI`.

## Estructura

```
migrations/     SQL numerado (yoyo): 001_init = ordenamientos, chunks, referencias
data/           PDFs (no se versionan; se montan como volumen)
src/app/        config, migrate, ingest/, llm/, tools/  (graph.py y api.py llegan en la fase 3)
src/ui/         Chainlit (fase 4)
src/evals/      golden set y DeepEval (fase 3)
tests/          unit e integración
```

Chainlit (fase 4) y DeepEval (fase 3) se agregan con `uv add` al llegar a esas fases.
