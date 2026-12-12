# Stack app: lo que cambia con el código (Chainlit, la API y los jobs en Cloud Run). No guarda
# datos: se puede borrar y volver a crear. Lo permanente está en infra/base.

terraform {
  required_version = ">= 1.11"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
  }

  # Mismo bucket que infra/base; llega por -backend-config (scripts/nube.sh).
  backend "gcs" {
    prefix = "app"
  }
}

provider "google" {
  project = var.proyecto
  region  = var.region
}

# Red, cuentas, secretos y bucket: las salidas de infra/base.
data "terraform_remote_state" "base" {
  backend = "gcs"
  config = {
    bucket = var.bucket_estado
    prefix = "base"
  }
}
