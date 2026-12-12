# PDFs, imagenes.yaml y los CSV de las evals. El bucket del estado de OpenTofu no está aquí:
# lo crea make nube-bootstrap, porque tiene que existir antes.
resource "google_storage_bucket" "datos" {
  name                        = "${var.proyecto}-datos"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  depends_on = [google_project_service.apis]
}

resource "google_artifact_registry_repository" "imagenes" {
  repository_id = "rag"
  location      = var.region
  format        = "DOCKER"
  description   = "Imágenes de la app"

  # Se guardan las 5 más recientes, para poder volver a una anterior; lo demás se borra.
  cleanup_policies {
    id     = "conservar-recientes"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }
  cleanup_policies {
    id     = "borrar-viejas"
    action = "DELETE"
    condition {
      older_than = "604800s" # 7 días
    }
  }

  depends_on = [google_project_service.apis]
}
