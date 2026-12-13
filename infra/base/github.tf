# Despliegue desde GitHub Actions (.github/workflows/despliegue.yml), sin llaves guardadas: GitHub
# firma un token por corrida y GCP lo cambia por credenciales que duran minutos.
#
# Son dos cuentas. `plan` construye la imagen y calcula los cambios; `despliegue` los aplica, y
# solo la puede usar el entorno `nube`, que en GitHub espera una aprobación.

resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "github"
  display_name              = "GitHub Actions"

  depends_on = [google_project_service.apis]
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "repo"
  display_name                       = "Repo del proyecto"

  # Un job sin entorno no trae `environment`, y GCP lo rechaza.
  attribute_mapping = {
    "google.subject"        = "assertion.sub"
    "attribute.environment" = "assertion.environment"
  }

  # Por id y no por nombre: un nombre de repo se puede liberar y volver a registrar.
  attribute_condition = join(" && ", [
    "assertion.repository_id == '${var.repositorio_id}'",
    "assertion.ref == 'refs/heads/${var.rama_despliegue}'",
  ])

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

locals {
  # Cuenta → entorno de GitHub que la puede usar.
  entornos = { plan = "plan", despliegue = "nube" }

  bucket_estado = "${var.proyecto}-tofu" # lo crea make nube-bootstrap
}

resource "google_service_account_iam_member" "github" {
  for_each = local.entornos

  service_account_id = google_service_account.piezas[each.key].name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.environment/${each.value}"
}

# ---------- Proyecto ----------

# Cloud Run no permite acotar la creación de servicios a uno solo, así que estos van al proyecto.
# `run.developer` no puede cambiar quién invoca un servicio: un despliegue no abre la API.
resource "google_project_iam_member" "github" {
  for_each = {
    "plan/run"            = { cuenta = "plan", rol = "roles/run.viewer" }
    "despliegue/run"      = { cuenta = "despliegue", rol = "roles/run.developer" }
    "despliegue/base"     = { cuenta = "despliegue", rol = "roles/cloudsql.viewer" } # si está encendida
    "despliegue/registro" = { cuenta = "despliegue", rol = "roles/logging.viewer" }  # lo que imprime la migración
  }

  project = var.proyecto
  role    = each.value.rol
  member  = google_service_account.piezas[each.value.cuenta].member
}

# Para desplegar algo que corre como otra cuenta hay que poder usarla.
resource "google_service_account_iam_member" "despliegue_usa" {
  for_each = toset(local.agente)

  service_account_id = google_service_account.piezas[each.key].name
  role               = "roles/iam.serviceAccountUser"
  member             = google_service_account.piezas["despliegue"].member
}

# ---------- Imágenes ----------

resource "google_artifact_registry_repository_iam_member" "github" {
  for_each = {
    plan       = "roles/artifactregistry.writer"
    despliegue = "roles/artifactregistry.reader"
  }

  repository = google_artifact_registry_repository.imagenes.name
  location   = google_artifact_registry_repository.imagenes.location
  role       = each.value
  member     = google_service_account.piezas[each.key].member
}

# ---------- Estado de OpenTofu ----------

# Las dos leen el estado, que no guarda secretos. `plan` solo puede agregar planes nuevos, y
# `despliegue` solo puede escribir el estado de infra/app: ninguna toca el de infra/base.
resource "google_storage_bucket_iam_member" "estado_lectura" {
  for_each = local.entornos

  bucket = local.bucket_estado
  role   = "roles/storage.objectViewer"
  member = google_service_account.piezas[each.key].member
}

resource "google_storage_bucket_iam_member" "estado_escritura" {
  for_each = {
    plan       = { rol = "roles/storage.objectCreator", carpeta = "planes" }
    despliegue = { rol = "roles/storage.objectUser", carpeta = "app" }
  }

  bucket = local.bucket_estado
  role   = each.value.rol
  member = google_service_account.piezas[each.key].member

  condition {
    title      = "solo-${each.value.carpeta}"
    expression = "resource.name.startsWith('projects/_/buckets/${local.bucket_estado}/objects/${each.value.carpeta}/')"
  }
}
