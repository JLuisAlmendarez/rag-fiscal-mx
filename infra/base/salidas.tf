# Lo que necesita infra/app para conectar los servicios.

output "red" {
  value = google_compute_network.principal.id
}

output "subred" {
  value = google_compute_subnetwork.run.id
}

output "bucket_datos" {
  value = google_storage_bucket.datos.name
}

output "repositorio_imagenes" {
  value = "${var.region}-docker.pkg.dev/${var.proyecto}/${google_artifact_registry_repository.imagenes.repository_id}"
}

output "cuentas" {
  value = { for pieza, cuenta in google_service_account.piezas : pieza => cuenta.email }
}

# Lo lee make nube-github para guardarlo como variable del repo.
output "proveedor_github" {
  value = google_iam_workload_identity_pool_provider.github.name
}

output "secretos" {
  value = { for nombre, secreto in google_secret_manager_secret.app : nombre => secreto.secret_id }
}
