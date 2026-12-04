# Imagen única de la aplicación: migraciones, ingesta, API y (fase 4) Chainlit.
FROM python:3.13-slim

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
RUN uv sync --frozen --no-dev

# El contenedor no corre como root: si alguien lo compromete, no tiene permisos de administrador.
RUN useradd --create-home --uid 1000 app
USER app

# Los PDFs no se copian: se montan como volumen en /app/data.
CMD ["python", "-m", "app.migrate"]
