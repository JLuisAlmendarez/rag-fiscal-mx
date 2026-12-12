locals {
  agente = ["chainlit", "api", "jobs"] # los jobs incluyen las evals, que corren el agente

  # Secreto → quién lo lee.
  secretos = {
    anthropic-api-key    = local.agente
    openai-api-key       = local.agente
    voyage-api-key       = local.agente
    langfuse-public-key  = local.agente
    langfuse-secret-key  = local.agente
    database-url         = local.agente
    chainlit-auth-secret = ["chainlit"]
  }

  lecturas = merge([
    for secreto, cuentas in local.secretos : {
      for cuenta in cuentas : "${secreto}/${cuenta}" => { secreto = secreto, cuenta = cuenta }
    }
  ]...)
}

# Nacen vacíos. Las llaves externas las sube make nube-secretos desde el .env, sin pasar por
# OpenTofu; las dos que solo usa la app se generan abajo.
resource "google_secret_manager_secret" "app" {
  for_each = local.secretos

  secret_id = each.key
  replication {
    auto {}
  }

  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_iam_member" "lectura" {
  for_each = local.lecturas

  secret_id = google_secret_manager_secret.app[each.value.secreto].id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.piezas[each.value.cuenta].member
}

resource "google_secret_manager_secret_version" "database_url" {
  secret = google_secret_manager_secret.app["database-url"].id
  secret_data_wo = format(
    "postgresql://%s:%s@%s:5432/%s?sslmode=require",
    google_sql_user.rag.name,
    ephemeral.random_password.base.result,
    google_sql_database_instance.principal.private_ip_address,
    google_sql_database.rag.name,
  )
  secret_data_wo_version = var.version_secretos
}

# Firma las sesiones del login de Chainlit.
ephemeral "random_password" "chainlit" {
  length  = 64
  special = false
}

resource "google_secret_manager_secret_version" "chainlit_auth" {
  secret                 = google_secret_manager_secret.app["chainlit-auth-secret"].id
  secret_data_wo         = ephemeral.random_password.chainlit.result
  secret_data_wo_version = var.version_secretos
}
