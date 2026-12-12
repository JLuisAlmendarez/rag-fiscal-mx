# Los valores los pasa scripts/nube.sh como TF_VAR_*.

variable "proyecto" {
  description = "Id del proyecto de GCP."
  type        = string
}

variable "region" {
  description = "Región de los servicios; la misma de infra/base."
  type        = string
  default     = "us-central1"
}

variable "bucket_estado" {
  description = "Bucket con el estado de infra/base."
  type        = string
}

variable "etiqueta" {
  description = "Etiqueta de las imágenes: el commit con el que se construyeron."
  type        = string

  validation {
    condition     = can(regex("^[0-9a-f]{12}$", var.etiqueta))
    error_message = "Debe ser un commit de 12 caracteres; así se sabe qué código corre."
  }
}

variable "langfuse_host" {
  description = "URL de Langfuse Cloud, según la región de la cuenta."
  type        = string

  validation {
    condition     = startswith(var.langfuse_host, "https://")
    error_message = "Debe empezar con https://."
  }
}
