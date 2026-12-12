output "urls" {
  value = { for nombre, servicio in google_cloud_run_v2_service.servicios : nombre => servicio.uri }
}

output "imagen" {
  value = local.imagen
}
