# Los valores salen del .env (NUBE_*): scripts/nube.sh los pasa como TF_VAR_*.

variable "proyecto" {
  description = "Id del proyecto de GCP."
  type        = string
}

variable "region" {
  description = "Región de todos los recursos."
  type        = string
  default     = "us-central1"
}

variable "cuenta_facturacion" {
  description = "Id de la cuenta de facturación (XXXXXX-XXXXXX-XXXXXX), para el presupuesto."
  type        = string

  validation {
    condition     = can(regex("^[0-9A-F]{6}-[0-9A-F]{6}-[0-9A-F]{6}$", var.cuenta_facturacion))
    error_message = "Debe tener la forma XXXXXX-XXXXXX-XXXXXX."
  }
}

variable "presupuesto_monto" {
  description = "Presupuesto mensual, en la moneda de la cuenta de facturación."
  type        = number
  default     = 10
}

variable "presupuesto_moneda" {
  description = "Moneda de la cuenta de facturación. Si no coincide, GCP rechaza el presupuesto."
  type        = string
  default     = "USD"
}

variable "version_secretos" {
  description = "Súbelo en 1 para generar otra contraseña de la base y otra firma de sesiones."
  type        = number
  default     = 1
}

variable "repositorio_id" {
  description = "Id numérico del repo de GitHub que puede desplegar (gh api repos/DUEÑO/REPO --jq .id)."
  type        = string
  default     = "1483836184"
}

variable "rama_despliegue" {
  description = "Única rama desde la que se despliega."
  type        = string
  default     = "gcp"
}
