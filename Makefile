# Comandos frecuentes del proyecto. `make` sin argumentos muestra la ayuda.
# Cada objetivo documentado lleva un comentario `##` que aparece en `make help`.

.DEFAULT_GOAL := help
.PHONY: help install env up down restart ps logs migrate db ingest \
        usuario usuario-hash usuarios-prueba usuarios lint format typecheck test test-int check \
        eval-comparar eval-busqueda probar-llm agente grafo api ui clean \
        nube-bootstrap nube-base-plan nube-base-up nube-secretos nube-encender nube-apagar \
        nube-check nube-imagen nube-app-plan nube-app-up nube-datos nube-migrar \
        nube-ingesta nube-usuario nube-usuarios nube-evals nube-github

COMPOSE := docker compose

## ---------- Entorno ----------

install: ## Instala dependencias (genera/actualiza uv.lock) y el hook de pre-commit
	uv sync
	uv run pre-commit install

env: ## Crea .env con secretos aleatorios (no sobrescribe uno existente)
	uv run python scripts/init_env.py

## ---------- Servicios (Docker) ----------

up: ## Levanta Postgres, Chainlit (:8000), la API (:8001) y Langfuse; reconstruye si cambió el código
	$(COMPOSE) up -d --build

down: ## Detiene los servicios (los datos se conservan en los volúmenes)
	$(COMPOSE) down

restart: down up ## Reinicia los servicios

ps: ## Muestra el estado de los servicios
	$(COMPOSE) ps

logs: ## Sigue los logs; uno solo con: make logs s=langfuse-web
	$(COMPOSE) logs -f --tail=100 $(s)

migrate: ## Aplica las migraciones pendientes a la base de la app
	uv run python -m app.migrate

ingest: ## Ingesta los PDFs y embebe lo nuevo (ARGS="--sin-embeddings", "--solo LISR"...)
	uv run python -m app.ingest $(ARGS)

usuario: ## Crea un usuario de Chainlit o cambia su contraseña: make usuario U=jluis ROL=admin
	uv run python -m app.usuarios crear $(U) --rol $(or $(ROL),usuario)

usuario-hash: ## Pide una contraseña e imprime su hash, para crear el usuario en la nube
	@uv run python -m app.usuarios hash

usuarios-prueba: ## Crea ana, beto y carla con la contraseña genérica «prueba-123»
	uv run python -m app.usuarios prueba

usuarios: ## Lista los usuarios de Chainlit
	uv run python -m app.usuarios listar

db: ## Abre psql dentro del Postgres de la app
	$(COMPOSE) exec db psql -U rag -d rag

## ---------- Calidad ----------

lint: ## Revisa el código con ruff (sin modificarlo)
	uv run ruff check .

format: ## Formatea y corrige lo que ruff puede arreglar solo
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## Revisa tipos con Pyright (modo strict)
	uv run pyright

test: ## Corre los unit tests
	uv run pytest

test-int: ## Corre los tests de integración (Postgres real con Docker)
	uv run pytest -m integration

check: ## Todo lo que corre CI: lint, formato, tipos y unit tests
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright
	uv run pytest

clean: ## Borra cachés locales (no toca .venv ni los datos de Docker)
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +

## ---------- Evaluación ----------

eval-comparar: ## Golden set: rag_rerank vs agente, a CSV (gasta tokens; tope 0.50 USD)
	uv run python -m evals.comparar $(ARGS)

eval-busqueda: ## Solo recuperación: vector vs vector + reranker, a CSV (gasta Voyage, no Claude)
	uv run python -m evals.busqueda $(ARGS)

probar-llm: ## Dos llamadas reales a Claude: respuesta, tokens, costo y caché (< 1 centavo)
	uv run python scripts/probar_llm.py

## ---------- Agente ----------

agente: ## Pregunta al agente y muestra cada paso: make agente P="¿Tasa general del IVA?"
	uv run python -m app.agente "$(P)"

grafo: ## Imprime el diagrama Mermaid del grafo (pégalo en mermaid.live); no gasta nada
	uv run python -m app.agente --grafo

api: ## La API en local con recarga (http://localhost:8001/docs); para antes: docker compose stop api
	uv run uvicorn app.api:app --reload --port 8001

ui: ## Chainlit fuera de Docker para desarrollar, con recarga al editar (para antes: docker compose stop ui)
	uv run chainlit run src/ui/chat.py -w

## ---------- Nube (GCP) ----------

nube-bootstrap: ## Una sola vez: APIs mínimas y el bucket del estado de OpenTofu
	bash scripts/nube.sh bootstrap

nube-base-plan: ## Muestra qué cambiaría en infra/base, sin aplicar nada
	bash scripts/nube.sh base-plan

nube-base-up: ## Aplica infra/base (red, Cloud SQL, buckets, secretos...); pide confirmación
	bash scripts/nube.sh base-up

nube-github: ## Una sola vez: entornos y variables del repo para desplegar desde GitHub Actions
	bash scripts/nube.sh github

nube-secretos: ## Sube las llaves del .env a Secret Manager (solo las que cambiaron)
	bash scripts/nube.sh secretos

nube-imagen: ## Construye las imágenes del commit actual y las sube a Artifact Registry
	bash scripts/nube.sh imagen

nube-app-plan: ## Muestra qué cambiaría en infra/app; otra versión con TAG=<commit>
	TAG="$(TAG)" bash scripts/nube.sh app-plan

nube-app-up: ## Despliega a mano (migra, luego cambia los servicios); pide confirmación. Volver atrás: TAG=<commit>
	TAG="$(TAG)" bash scripts/nube.sh app-up

nube-datos: ## Sube los PDFs e imagenes.yaml al bucket de datos
	bash scripts/nube.sh datos

nube-migrar: ## Job: aplica las migraciones en Cloud SQL
	bash scripts/nube.sh migrar

nube-ingesta: ## Job: ingesta los PDFs del bucket (gasta Voyage si hay algo nuevo)
	bash scripts/nube.sh ingesta $(ARGS)

nube-usuario: ## Job: crea un usuario o cambia su contraseña; solo viaja el hash: U=jluis ROL=admin
	bash scripts/nube.sh usuario "$(U)" "$(or $(ROL),usuario)"

nube-usuarios: ## Job: lista los usuarios de la nube
	bash scripts/nube.sh usuarios

nube-evals: ## Job: golden set en la nube (gasta tokens; tope 0.50 USD): ARGS="--modos agente"
	bash scripts/nube.sh evals $(ARGS)

nube-encender: ## Enciende Cloud SQL (se cobra por hora)
	bash scripts/nube.sh encender

nube-apagar: ## Apaga Cloud SQL y lo comprueba
	bash scripts/nube.sh apagar

nube-check: ## Falla si Cloud SQL quedó encendida
	bash scripts/nube.sh check

## ---------- Ayuda ----------

help: ## Muestra esta ayuda
	@awk 'BEGIN {FS = ":.*## "} \
		/^## / { sub(/^## /, ""); printf "\n\033[1m%s\033[0m\n", $$0; next } \
		/^[a-zA-Z_-]+:.*## / { printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
