resource "google_sql_database_instance" "principal" {
  name                = "rag"
  region              = var.region
  database_version    = "POSTGRES_17"
  deletion_protection = true

  settings {
    # Explícita: desde Postgres 16 la de omisión es Enterprise Plus, que no tiene máquinas chicas.
    edition           = "ENTERPRISE"
    tier              = "db-f1-micro"
    availability_type = "ZONAL"
    activation_policy = "ALWAYS"

    disk_type       = "PD_SSD"
    disk_size       = 10
    disk_autoresize = false # un disco no se puede encoger: que no crezca (ni cueste) solo

    deletion_protection_enabled = true

    ip_configuration {
      # Sin IP pública: con la base apagada, esa IP se seguiría cobrando.
      ipv4_enabled    = false
      private_network = google_compute_network.principal.id
      ssl_mode        = "ENCRYPTED_ONLY"
    }

    # Sin respaldos: el corpus se vuelve a ingestar y los usuarios se vuelven a crear.
    backup_configuration {
      enabled = false
    }
  }

  lifecycle {
    # La encienden y apagan make nube-encender y nube-apagar: un apply no debe cambiarla.
    ignore_changes = [settings[0].activation_policy]
  }

  depends_on = [google_service_networking_connection.servicios]
}

resource "google_sql_database" "rag" {
  name     = "rag"
  instance = google_sql_database_instance.principal.name
}

# Efímera: existe durante el apply y no queda en el plan ni en el estado. El usuario y el
# secreto DATABASE_URL (secretos.tf) la reciben en el mismo apply.
ephemeral "random_password" "base" {
  length  = 40
  special = false # va dentro de una URL
}

resource "google_sql_user" "rag" {
  name                = "rag"
  instance            = google_sql_database_instance.principal.name
  password_wo         = ephemeral.random_password.base.result
  password_wo_version = var.version_secretos
}
