#!/usr/bin/env bash
# Operación de la nube (GCP). Se usa con make: nube-bootstrap, nube-base-plan, nube-base-up,
# nube-secretos, nube-encender, nube-apagar y nube-check.
#
# Del .env solo lee las variables que usa cada comando; a OpenTofu nunca le pasa llaves.
set -euo pipefail
cd "$(dirname "$0")/.."

INSTANCIA=rag

fallar() {
    echo "Error: $*" >&2
    exit 1
}

# Valor de una variable del .env (la última, como python-dotenv), sin comillas alrededor.
leer() {
    [[ -f .env ]] || fallar "falta el .env (make env)"
    sed -n "s/^$1=//p" .env | tail -n 1 | tr -d '\r' | sed -E "s/^([\"'])(.*)\1\$/\2/"
}

exigir() {
    local valor
    valor=$(leer "$1")
    [[ -n $valor ]] || fallar "falta $1 en el .env"
    printf '%s' "$valor"
}

PROYECTO=$(exigir NUBE_PROYECTO)
REGION=$(leer NUBE_REGION)
REGION=${REGION:-us-central1}
BUCKET_ESTADO="${PROYECTO}-tofu"

nube() { gcloud --project="$PROYECTO" --quiet "$@"; }

# Lo mínimo para que OpenTofu pueda arrancar: sus APIs y el bucket del estado.
bootstrap() {
    nube services enable cloudresourcemanager.googleapis.com serviceusage.googleapis.com \
        storage.googleapis.com billingbudgets.googleapis.com
    if nube storage buckets describe "gs://$BUCKET_ESTADO" >/dev/null 2>&1; then
        echo "El bucket gs://$BUCKET_ESTADO ya existe."
    else
        nube storage buckets create "gs://$BUCKET_ESTADO" --location="$REGION" \
            --uniform-bucket-level-access --public-access-prevention
    fi
    nube storage buckets update "gs://$BUCKET_ESTADO" --versioning
}

# tofu <plan|apply> en infra/base. apply muestra el plan y pide confirmación.
base() {
    local facturacion monto moneda
    facturacion=$(exigir NUBE_FACTURACION)
    monto=$(leer NUBE_PRESUPUESTO)
    moneda=$(leer NUBE_MONEDA)
    export TF_VAR_proyecto=$PROYECTO TF_VAR_region=$REGION TF_VAR_cuenta_facturacion=$facturacion
    export TF_VAR_presupuesto_monto=${monto:-10} TF_VAR_presupuesto_moneda=${moneda:-USD}
    tofu -chdir=infra/base init -input=false -reconfigure -backend-config="bucket=$BUCKET_ESTADO"
    tofu -chdir=infra/base "$1"
}

# Sube una llave del .env como versión nueva del secreto, solo si cambió. El valor va por
# stdin: no aparece en la lista de procesos ni en el estado de OpenTofu.
subir_secreto() {
    local secreto=$1 variable=$2 valor actual
    valor=$(exigir "$variable")
    actual=$(nube secrets versions access latest --secret="$secreto" 2>/dev/null || true)
    if [[ $valor == "$actual" ]]; then
        echo "$secreto: sin cambios"
        return
    fi
    printf '%s' "$valor" | nube secrets versions add "$secreto" --data-file=- >/dev/null
    echo "$secreto: versión nueva"
}

secretos() {
    subir_secreto anthropic-api-key ANTHROPIC_API_KEY
    subir_secreto openai-api-key OPENAI_API_KEY
    subir_secreto voyage-api-key VOYAGE_API_KEY
    # Las de Langfuse Cloud, no las del Langfuse local.
    subir_secreto langfuse-public-key NUBE_LANGFUSE_PUBLIC_KEY
    subir_secreto langfuse-secret-key NUBE_LANGFUSE_SECRET_KEY
}

politica() {
    nube sql instances describe "$INSTANCIA" --format='value(settings.activationPolicy)'
}

encender() {
    nube sql instances patch "$INSTANCIA" --activation-policy=ALWAYS
    echo "Base encendida. Al terminar: make nube-apagar"
}

apagar() {
    nube sql instances patch "$INSTANCIA" --activation-policy=NEVER
    check
}

# Falla si la base está encendida, o si no se pudo saber.
check() {
    local actual
    actual=$(politica) || fallar "no se pudo consultar la base"
    [[ $actual == NEVER ]] || fallar "la base NO está apagada (${actual:-sin respuesta}). Apágala: make nube-apagar"
    echo "Base apagada: solo se paga el disco."
}

case "${1:-}" in
    bootstrap | secretos | encender | apagar | check) "$1" ;;
    base-plan) base plan ;;
    base-up) base apply ;;
    *) fallar "uso: scripts/nube.sh bootstrap|base-plan|base-up|secretos|encender|apagar|check" ;;
esac
