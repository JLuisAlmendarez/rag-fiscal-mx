# Red privada: Cloud Run entra por la subred (Direct VPC egress) y llega a Cloud SQL por el
# rango reservado para los servicios de Google. No hay NAT: la salida a internet de Cloud Run
# (Anthropic, Voyage, Langfuse) no pasa por esta red.

resource "google_compute_network" "principal" {
  name                    = "rag"
  auto_create_subnetworks = false

  depends_on = [google_project_service.apis]
}

resource "google_compute_subnetwork" "run" {
  name                     = "rag-run"
  network                  = google_compute_network.principal.id
  region                   = var.region
  ip_cidr_range            = "10.10.0.0/24"
  private_ip_google_access = true
}

resource "google_compute_global_address" "servicios" {
  name          = "rag-servicios"
  network       = google_compute_network.principal.id
  purpose       = "VPC_PEERING"
  address_type  = "INTERNAL"
  address       = "10.20.0.0"
  prefix_length = 20
}

resource "google_service_networking_connection" "servicios" {
  network                 = google_compute_network.principal.id
  service                 = "servicenetworking.googleapis.com"
  reserved_peering_ranges = [google_compute_global_address.servicios.name]
}
