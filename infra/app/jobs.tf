# La base no tiene IP pública: toda su administración pasa por estos jobs. Los argumentos de
# cada ejecución los pone scripts/nube.sh (make nube-ingesta ARGS=...).

# Con cada versión: primero los jobs reciben la imagen nueva, luego corren las migraciones y
# al final cambian los servicios. Si la migración falla, los servicios siguen en la anterior.
resource "terraform_data" "migracion" {
  triggers_replace = var.etiqueta

  provisioner "local-exec" {
    command = "bash ../../scripts/nube.sh migrar"
  }

  depends_on = [google_cloud_run_v2_job.jobs]
}

locals {
  jobs = {
    migrar = {
      comando       = ["python", "-m", "app.migrate"]
      imagen        = local.imagen
      memoria       = "512Mi"
      tiempo_maximo = "600s"
      variables     = {}
      secretos      = local.secreto_base
      bucket        = null
    }
    ingesta = {
      comando       = ["python", "-m", "app.ingest"]
      imagen        = local.imagen
      memoria       = "2Gi"
      tiempo_maximo = "3600s"
      variables     = {}
      secretos      = merge(local.secreto_base, local.secreto_voyage)
      bucket        = "lectura"
    }
    usuarios = {
      comando       = ["python", "-m", "app.usuarios"]
      imagen        = local.imagen
      memoria       = "512Mi"
      tiempo_maximo = "300s"
      variables     = {}
      secretos      = local.secreto_base
      bucket        = null
    }
    evals = {
      comando       = ["python", "-m", "evals.comparar"]
      imagen        = local.imagen_evals # la única con DeepEval
      memoria       = "2Gi"
      tiempo_maximo = "7200s" # con --juez tarda unos 35 minutos
      variables     = merge(local.variables_agente, { RESULTADOS_DIR = "/app/data/resultados" })
      secretos      = local.secretos_agente
      bucket        = "escritura"
    }
  }
}

resource "google_cloud_run_v2_job" "jobs" {
  for_each = local.jobs

  name                = "rag-${each.key}"
  location            = var.region
  deletion_protection = false

  template {
    template {
      service_account       = local.base.cuentas["jobs"]
      execution_environment = "EXECUTION_ENVIRONMENT_GEN2"
      timeout               = each.value.tiempo_maximo
      max_retries           = 0 # repetir solo podría pagar dos veces las llamadas a los modelos

      containers {
        image   = each.value.imagen
        command = each.value.comando

        resources {
          limits = { cpu = "1", memory = each.value.memoria }
        }

        dynamic "env" {
          for_each = each.value.variables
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
                version = "latest"
              }
            }
          }
        }

        # El bucket tiene la misma forma que data/ en el repo, más resultados/ (los CSV).
        dynamic "volume_mounts" {
          for_each = each.value.bucket == null ? [] : ["datos"]
          content {
            name       = volume_mounts.value
            mount_path = "/app/data"
          }
        }
      }

      dynamic "volumes" {
        for_each = each.value.bucket == null ? [] : ["datos"]
        content {
          name = volumes.value
          gcs {
            bucket        = local.base.bucket_datos
            read_only     = each.value.bucket == "lectura"
            mount_options = ["uid=1000", "gid=1000"] # el usuario de la imagen, que no es root
          }
        }
      }

      vpc_access {
        egress = "PRIVATE_RANGES_ONLY"
        network_interfaces {
          network    = local.base.red
          subnetwork = local.base.subred
        }
      }
    }
  }
}
