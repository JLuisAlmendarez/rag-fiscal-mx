# rag-fiscal-mx

RAG agéntico sobre el CFF, la LISR y la LIVA y sus tres reglamentos. El agente sigue las
referencias de reglamento a ley y responde distinguiendo qué dice cada nivel.

Estado: fases 0 (base) y 1 (ingesta) terminadas; **fase 2** (búsqueda) en curso.

## Requisitos

- [uv](https://docs.astral.sh/uv/) y Python 3.13
- Docker con Compose v2 (Langfuse pide unos 4 GB de RAM libres)

## Arranque local

```bash
make install    # dependencias + hook de pre-commit
make env        # crea .env; luego pega ANTHROPIC_API_KEY y VOYAGE_API_KEY
                # (la de Voyage se crea en MongoDB Atlas)
make up         # Postgres, Chainlit (http://localhost:8000), API (http://localhost:8001/docs) y Langfuse
make migrate    # aplica migrations/
make ingest     # PDFs → chunks, vectores (Voyage) y aristas en Postgres
make usuario U=jluis ROL=admin   # su usuario para entrar a Chainlit (pide la contraseña)
make usuarios-prueba            # ana, beto y carla con la contraseña «prueba-123»
```

Los usuarios con rol `usuario` tienen límites (`LIMITE_PREGUNTAS_HORA`, 20 por hora, y
`LIMITE_USD_DIA`, 0.10 USD por día en Ciudad de México); `admin` no. Cada pregunta queda en
la tabla `consumo` y una pregunta rechazada no llama a Claude.

La API privada usa los mismos usuarios (HTTP Basic), límites y trazas:

```bash
curl -u jluis http://localhost:8001/query -H 'Content-Type: application/json' \
     -d '{"pregunta": "¿Cuánto del aguinaldo no paga ISR?"}'
```

La respuesta trae `respuesta`, `articulos` (los que leyó el agente), `llamadas`, `costo_usd`,
`latencia_s` y `conversacion`: mándela en la siguiente pregunta para continuar el hilo.

La ingesta espera los PDFs de diputados.gob.mx con estos nombres: `data/leyes/{CFF,LISR,LIVA}.pdf`
y `data/reglamentos/{RCFF,RLISR,RLIVA}.pdf`. Correrla otra vez sin cambios no gasta tokens; las
opciones van en `ARGS` (`make ingest ARGS="--sin-embeddings"`, `--solo LISR`, `--reembeber`,
`--sin-tope`).

- Postgres de la app: `localhost:5433` (usuario `rag`, base `rag`); `make db` abre psql
- Langfuse: <http://localhost:3000>, con `LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD`
  del `.env`. El proyecto y sus llaves se crean solos en el primer arranque. Cada pregunta
  (Chainlit, `make agente` o `make eval-comparar`) deja una traza con cada llamada a Claude
  (tokens, caché y costo) y cada herramienta; las de un mismo chat comparten sesión. RFC,
  CURP, correos, teléfonos, CLABE y tarjetas se enmascaran antes de enviarse. Sin
  `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` no se envía nada.

`make` sin argumentos lista todos los comandos.

## Calidad

```bash
make check      # lo mismo que CI: ruff, formato, Pyright strict y unit tests
make test-int   # tests contra Postgres real (Docker vía testcontainers)
make format     # formatea y corrige lo automático
```

Para correr los de integración contra un Postgres vacío propio:
`TEST_DATABASE_URL=postgresql://... make test-int`. La regresión contra el corpus
(`tests/test_corpus.py`) se salta si los PDFs no están en `data/`.

CI (GitHub Actions) corre ruff, Pyright y los unit tests en cada push y PR, y después los de
integración; aparte, Trivy revisa dependencias, secretos y el Dockerfile. Para bloquear merges,
activa la protección de rama en `main` exigiendo el check `CI`.

## Evaluación

```bash
make eval-comparar                          # golden set: rag_rerank y agente (Haiku ~0.10 USD)
make eval-comparar ARGS="--solo G11 G13"    # solo esos casos, para depurar
make eval-comparar ARGS="--modos sin_rag rag_rerank agente"  # agrega lo que Claude sabe sin buscar
make eval-comparar ARGS="--tope 0.20"       # tope de gasto de la corrida (por omisión, 0.50 USD)
make eval-comparar ARGS="--recalificar resultados/comparacion-....csv"  # sin APIs
make eval-comparar ARGS="--juez"            # + faithfulness y relevancia con DeepEval (Haiku de juez)
make eval-comparar ARGS="--modos rag_vector rag_rerank agente --juez --tope 0.70"  # los tres, juzgados
```

Para medir solo la búsqueda, sin Claude:

```bash
make eval-busqueda                          # vector top 5 vs top 30 del vector + reranker
make eval-busqueda ARGS="--solo G01 G11"
```

`eval-busqueda` escribe `resultados/busqueda-AAAAMMDD-HHMM.csv` con hit, recall y MRR por
variante y el lugar de cada artículo del núcleo entre los 30 candidatos: si no está ni ahí,
el reranker no puede rescatarlo.

El golden set (`src/evals/golden.yaml`) tiene 30 evals en seis subsecciones de 5: brecha
de vocabulario, puente ley-reglamento, ambiguas, por número, fuera de alcance y premisa
falsa.

Cada corrida escribe `resultados/comparacion-AAAAMMDD-HHMM.csv`: una fila por caso y modo,
con el valor esperado y el obtenido, los artículos citados y, en modo RAG, hit, recall y
MRR de la búsqueda. Al final imprime los aciertos por modo y por grupo.

## Estructura

```
migrations/     SQL numerado (yoyo), con rollback: 001_init = ordenamientos, chunks, referencias;
                002_derogados_y_externas = artículos derogados y normas fuera del corpus
data/           PDFs (no se versionan; se montan como volumen) e imagenes.yaml (tarifas y fórmulas)
src/app/        config, migrate, ingest/, llm/, tools/, agente/ (grafo de LangGraph; api.py llega después)
src/ui/         Chainlit: el agente en el navegador, con memoria por chat
src/evals/      golden set verificable (fase 2), comparaciones y DeepEval (fase 3)
tests/          unit e integración
```

DeepEval es dependencia de desarrollo: el juez es Claude a través de `llm/`, y su telemetría está apagada.
