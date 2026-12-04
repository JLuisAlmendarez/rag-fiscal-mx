# rag-fiscal-mx

RAG agéntico sobre el CFF, la LISR y la LIVA y sus tres reglamentos. El agente sigue las
referencias de reglamento a ley y responde distinguiendo qué dice cada nivel.

Estado: **fase 0** (base del proyecto).

## Requisitos

- [uv](https://docs.astral.sh/uv/) y Python 3.13
- Docker con Compose v2 (Langfuse pide unos 4 GB de RAM libres)

## Arranque local

```bash
make install    # dependencias + hook de pre-commit
make env        # crea .env; luego pega ANTHROPIC_API_KEY y VOYAGE_API_KEY
                # (la de Voyage se crea en MongoDB Atlas)
make up         # Postgres de la app + Langfuse
make migrate    # aplica migrations/
```

- Postgres de la app: `localhost:5433` (usuario `rag`, base `rag`); `make db` abre psql
- Langfuse: <http://localhost:3000>, con `LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD`
  del `.env`. El proyecto y sus llaves se crean solos en el primer arranque.

`make` sin argumentos lista todos los comandos.

## Calidad

```bash
make check      # lo mismo que CI: ruff, formato, Pyright strict y unit tests
make test-int   # tests contra Postgres real (Docker vía testcontainers)
make format     # formatea y corrige lo automático
```

Para correr los de integración contra un Postgres vacío propio:
`TEST_DATABASE_URL=postgresql://... make test-int`.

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
