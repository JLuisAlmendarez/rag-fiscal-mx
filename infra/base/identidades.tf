# Una cuenta de servicio por pieza, sin llaves descargables. Las de la app no tienen roles a
# nivel de proyecto; los permisos de las dos de GitHub Actions están en github.tf.

locals {
  cuentas = {
    chainlit   = "Chainlit en Cloud Run"
    api        = "API en Cloud Run"
    jobs       = "Migraciones, ingesta, usuarios y evals"
    plan       = "GitHub Actions: imagen y plan"
    despliegue = "GitHub Actions"
  }
}

resource "google_service_account" "piezas" {
  for_each = local.cuentas

  account_id   = "rag-${each.key}"
  display_name = each.value

  depends_on = [google_project_service.apis]
}

# Los jobs leen los PDFs y escriben los CSV de las evals.
resource "google_storage_bucket_iam_member" "jobs_datos" {
  bucket = google_storage_bucket.datos.name
  role   = "roles/storage.objectUser"
  member = google_service_account.piezas["jobs"].member
}
