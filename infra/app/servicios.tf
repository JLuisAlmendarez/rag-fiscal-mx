locals {
  servicios = {
    chainlit = {
      comando = ["chainlit", "run", "src/ui/chat.py", "--host", "0.0.0.0", "--port", "8080", "--headless"]
      # Abierto a internet: quien entra se identifica con el login de la app.
      publico = true
      # Cada chat es un WebSocket, y Cloud Run lo corta al llegar a este tiempo: 60 min es el tope.
      tiempo_maximo = "3600s"
      secretos      = merge(local.secretos_agente, { CHAINLIT_AUTH_SECRET = "chainlit-auth-secret" })
    }
    api = {
      comando = ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8080"]
      # Solo entra quien tiene permiso de IAM (run.invoker), y además pide usuario y contraseña.
      publico       = false
      tiempo_maximo = "300s"
      secretos      = local.secretos_agente
    }
  }
}

resource "google_cloud_run_v2_service" "servicios" {
  for_each = local.servicios

  name                 = "rag-${each.key}"
  location             = var.region
  ingress              = "INGRESS_TRAFFIC_ALL"
  invoker_iam_disabled = each.value.publico
  deletion_protection  = false # no guarda datos

  template {
    service_account       = local.base.cuentas[each.key]
    execution_environment = "EXECUTION_ENVIRONMENT_GEN2"
    timeout               = each.value.tiempo_maximo

    scaling {
      min_instance_count = 0 # sin uso, no cuesta
      # Una: el tope de conexiones a la base es por instancia (DB_CONEXIONES).
      max_instance_count = 1
    }

    containers {
      image   = local.imagen
      command = each.value.comando

      ports {
        container_port = 8080
      }

      resources {
        limits            = { cpu = "1", memory = "1Gi" }
        cpu_idle          = true # se cobra CPU solo mientras atiende peticiones
        startup_cpu_boost = true
      }

      # Que el puerto abra, no /salud: así se puede desplegar con la base apagada.
      startup_probe {
        period_seconds    = 5
        timeout_seconds   = 3
        failure_threshold = 24
        tcp_socket {
          port = 8080
        }
      }

      dynamic "env" {
        for_each = local.variables_agente
        content {
          name  = env.key
          value = env.value
        }
      }

      dynamic "env" {
        for_each = each.value.secretos
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = local.base.secretos[env.value]
              version = "latest" # se lee al arrancar cada instancia
            }
          }
        }
      }
    }

    # A la base, por la red privada; a internet (Anthropic, Voyage...), directo.
    vpc_access {
      egress = "PRIVATE_RANGES_ONLY"
      network_interfaces {
        network    = local.base.red
        subnetwork = local.base.subred
      }
    }
  }

  depends_on = [terraform_data.migracion]
}
