# Stack base: lo que guarda datos o casi nunca cambia. Se aplica a mano (make nube-base-up).
# Los servicios de Cloud Run van aparte, en infra/app, y se despliegan solos.

terraform {
  # 1.11: atributos de solo escritura (*_wo), para que ningún secreto quede en el estado.
  required_version = ">= 1.11"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }

  # El bucket lo crea `make nube-bootstrap` y llega por -backend-config (scripts/nube.sh).
  backend "gcs" {
    prefix = "base"
  }
}

provider "google" {
  project = var.proyecto
  region  = var.region

  # La API de presupuestos cobra su cuota a un proyecto; con credenciales de usuario hay que
  # decirle a cuál.
  user_project_override = true
  billing_project       = var.proyecto
}

data "google_project" "actual" {
  project_id = var.proyecto
}
