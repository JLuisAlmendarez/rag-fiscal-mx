# Avisa, no corta el gasto. Sin destinatarios explícitos, los correos llegan a los
# administradores de la cuenta de facturación.
resource "google_billing_budget" "mensual" {
  billing_account = var.cuenta_facturacion
  display_name    = "rag-fiscal-mx"

  budget_filter {
    projects = ["projects/${data.google_project.actual.number}"]
    # Los créditos (como los de una cuenta nueva) esconderían el gasto hasta agotarse.
    credit_types_treatment = "EXCLUDE_ALL_CREDITS"
  }

  amount {
    specified_amount {
      currency_code = var.presupuesto_moneda
      units         = tostring(var.presupuesto_monto)
    }
  }

  # En el orden en que los devuelve la API; en otro, cada plan mostraría un cambio falso.
  dynamic "threshold_rules" {
    for_each = setproduct(["CURRENT_SPEND", "FORECASTED_SPEND"], [0.5, 0.8])
    content {
      spend_basis       = threshold_rules.value[0]
      threshold_percent = threshold_rules.value[1]
    }
  }

  depends_on = [google_project_service.apis]
}
