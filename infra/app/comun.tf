locals {
  base = data.terraform_remote_state.base.outputs

  imagen       = "${local.base.repositorio_imagenes}/app:${var.etiqueta}"
  imagen_evals = "${local.base.repositorio_imagenes}/evals:${var.etiqueta}"

  # Variable de entorno → secreto. Cada pieza recibe solo los que usa.
  secreto_base   = { DATABASE_URL = "database-url" }
  secreto_voyage = { VOYAGE_API_KEY = "voyage-api-key" }
  secretos_agente = merge(local.secreto_base, local.secreto_voyage, {
    ANTHROPIC_API_KEY   = "anthropic-api-key"
    OPENAI_API_KEY      = "openai-api-key"
    LANGFUSE_PUBLIC_KEY = "langfuse-public-key"
    LANGFUSE_SECRET_KEY = "langfuse-secret-key"
  })

  variables_agente = { LANGFUSE_HOST = var.langfuse_host }
}
