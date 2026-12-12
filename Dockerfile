# Dos imágenes: `app` (migraciones, ingesta, usuarios, API y Chainlit; la de omisión) y
# `evals` (docker build --target evals), que agrega DeepEval.
FROM python:3.13-slim AS comun

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencias primero, para aprovechar la caché de capas.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY migrations ./migrations
COPY src ./src
COPY chainlit.md ./
COPY public ./public
COPY .chainlit/config.toml ./.chainlit/config.toml
COPY .chainlit/translations/es.json ./.chainlit/translations/es.json
RUN uv sync --frozen --no-dev

# El contenedor no corre como root: si alguien lo compromete, no tiene permisos de administrador.
# Chainlit escribe las traducciones que faltan (.chainlit/translations/; la de español va
# versionada) y los archivos de cada sesión (.files/): esas dos carpetas, y solo esas, son
# del usuario de la app. La configuración y el tema se quedan de root, de solo lectura.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p .chainlit/translations .files \
    && chown app:app .chainlit/translations .files
USER app

# ---------- Evals ----------
FROM comun AS evals
USER root
RUN uv sync --frozen --no-dev --group evals \
    && mkdir .deepeval && chown app:app .deepeval
USER app
CMD ["python", "-m", "evals.comparar"]

# ---------- Aplicación ----------
FROM comun AS app
# Los PDFs no se copian: se montan como volumen en /app/data.
CMD ["python", "-m", "app.migrate"]
