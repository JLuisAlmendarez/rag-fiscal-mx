#!/usr/bin/env bash
# Operación de la nube (GCP). Se usa con los objetivos nube-* de make (make help).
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
# En GitHub Actions no hay .env: llega como variable de entorno.
leer() {
    if [[ -n ${GITHUB_ACTIONS:-} ]]; then
        printf '%s' "${!1:-}"
        return
    fi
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
BUCKET_DATOS="${PROYECTO}-datos"
REGISTRO="${REGION}-docker.pkg.dev"
REPOSITORIO="${REGISTRO}/${PROYECTO}/rag"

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

iniciar() {
    tofu -chdir="infra/$1" init -input=false -reconfigure -backend-config="bucket=$BUCKET_ESTADO"
}

# tofu <plan|apply> en un stack. apply muestra el plan y pide confirmación.
stack() {
    iniciar "$1"
    tofu -chdir="infra/$1" "$2"
}

base() {
    local facturacion monto moneda
    facturacion=$(exigir NUBE_FACTURACION)
    monto=$(leer NUBE_PRESUPUESTO)
    moneda=$(leer NUBE_MONEDA)
    export TF_VAR_proyecto=$PROYECTO TF_VAR_region=$REGION TF_VAR_cuenta_facturacion=$facturacion
    export TF_VAR_presupuesto_monto=${monto:-10} TF_VAR_presupuesto_moneda=${moneda:-USD}
    stack base "$1"
}

# La etiqueta de las imágenes es el commit: TAG, o el actual.
etiqueta() {
    git rev-parse --verify --quiet --short=12 "${TAG:-HEAD}^{commit}" ||
        fallar "no existe el commit ${TAG:-HEAD}"
}

# Construye app y evals desde el commit, no desde la carpeta: lo que no está en git no entra.
# Sin --provenance, cada imagen es una sola versión en Artifact Registry, que conserva 5.
imagen() {
    local tag nombre
    tag=$(etiqueta)
    nube auth print-access-token |
        docker login -u oauth2accesstoken --password-stdin "https://$REGISTRO" >/dev/null
    for nombre in app evals; do
        git archive "$tag" | docker build --platform linux/amd64 --provenance=false --target "$nombre" \
            -t "$REPOSITORIO/$nombre:$tag" -
        docker push "$REPOSITORIO/$nombre:$tag"
    done
}

variables_app() {
    local host
    host=$(exigir NUBE_LANGFUSE_HOST)
    export TF_VAR_proyecto=$PROYECTO TF_VAR_region=$REGION TF_VAR_bucket_estado=$BUCKET_ESTADO
    export TF_VAR_etiqueta=$1 TF_VAR_langfuse_host=$host
}

app() {
    local tag nombre
    tag=$(etiqueta)
    if [[ $1 == apply ]]; then
        encendida # antes de cambiar los servicios se corren las migraciones
        for nombre in app evals; do
            nube artifacts docker images describe "$REPOSITORIO/$nombre:$tag" >/dev/null 2>&1 ||
                fallar "falta la imagen $nombre:$tag en Artifact Registry (make nube-imagen)"
        done
    fi
    variables_app "$tag"
    stack app "$1"
}

# Los dos pasos del despliegue desde GitHub: uno guarda el plan y el otro aplica justo ese. El
# archivo va al bucket del estado, que es privado; los artifacts de un repo público no lo son.
planear() {
    local tag
    tag=$(etiqueta)
    variables_app "$tag"
    iniciar app
    # Sin bloqueo: la cuenta que planea no puede escribir en el estado.
    tofu -chdir=infra/app plan -input=false -lock=false -out=despliegue.tfplan
    nube storage cp infra/app/despliegue.tfplan "gs://$BUCKET_ESTADO/planes/$1"
    if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
        {
            echo "Para desplegar \`$tag\`: enciende la base (\`make nube-encender\`) y aprueba."
            echo '```'
            tofu -chdir=infra/app show -no-color despliegue.tfplan
            echo '```'
        } >>"$GITHUB_STEP_SUMMARY"
    fi
}

aplicar() {
    nube storage cp "gs://$BUCKET_ESTADO/planes/$1" infra/app/despliegue.tfplan
    iniciar app
    tofu -chdir=infra/app apply -input=false despliegue.tfplan
}

# Una sola vez, después de base-up: los dos entornos del repo y las variables del despliegue.
# `nube` pide la aprobación de quien corre esto, y los dos aceptan solo la rama gcp.
github() {
    local repo yo entorno revisores host proveedor
    repo=$(gh repo view --json nameWithOwner --jq .nameWithOwner)
    yo=$(gh api user --jq .id)
    host=$(exigir NUBE_LANGFUSE_HOST)
    iniciar base >/dev/null
    proveedor=$(tofu -chdir=infra/base output -raw proveedor_github)
    for entorno in plan nube; do
        revisores='[]'
        [[ $entorno == plan ]] || revisores="[{\"type\": \"User\", \"id\": $yo}]"
        gh api --silent --method PUT "repos/$repo/environments/$entorno" --input - <<JSON
{"reviewers": $revisores,
 "deployment_branch_policy": {"protected_branches": false, "custom_branch_policies": true}}
JSON
        if ! gh api "repos/$repo/environments/$entorno/deployment-branch-policies" \
            --jq '.branch_policies[].name' | grep -qx gcp; then
            gh api --silent --method POST \
                "repos/$repo/environments/$entorno/deployment-branch-policies" -f name=gcp
        fi
    done
    gh variable set NUBE_PROYECTO --body "$PROYECTO"
    gh variable set NUBE_REGION --body "$REGION"
    gh variable set NUBE_LANGFUSE_HOST --body "$host"
    gh variable set NUBE_PROVEEDOR --body "$proveedor"
}

# El bucket queda con la misma forma que data/.
datos() {
    local carpeta
    for carpeta in leyes reglamentos rmf; do
        nube storage cp "data/$carpeta/*.pdf" "gs://$BUCKET_DATOS/$carpeta/"
    done
    nube storage cp data/imagenes.yaml "gs://$BUCKET_DATOS/"
}

# Corre un job, espera a que termine y muestra lo que imprimió. Falla si el job falló.
correr() {
    local job=$1 ejecucion exitosas fin="" opciones=()
    shift
    encendida
    if (($#)); then
        opciones=("--args=$(
            IFS=,
            printf '%s' "$*"
        )")
    fi
    ejecucion=$(nube run jobs execute "rag-$job" --region="$REGION" --async \
        --format='value(metadata.name)' "${opciones[@]}")
    [[ -n $ejecucion ]] || fallar "no se pudo iniciar rag-$job"
    echo "Corriendo $ejecucion..."
    while [[ -z $fin ]]; do
        sleep 5
        fin=$(nube run jobs executions describe "$ejecucion" --region="$REGION" \
            --format='value(status.completionTime)')
    done
    sleep 5 # los registros llegan con unos segundos de retraso
    nube logging read "resource.type=cloud_run_job AND labels.\"run.googleapis.com/execution_name\"=$ejecucion AND NOT textPayload=~\"mount-id=|^GCSFuse\"" \
        --order=asc --limit=1000 --format='value(textPayload)'
    exitosas=$(nube run jobs executions describe "$ejecucion" --region="$REGION" \
        --format='value(status.succeededCount)')
    [[ $exitosas == 1 ]] || fallar "$ejecucion falló"
}

# La contraseña se pide y se cifra aquí; a la nube solo viaja el hash.
usuario() {
    local hash
    [[ -n ${1:-} ]] || fallar "falta el nombre: make nube-usuario U=jluis ROL=admin"
    hash=$(uv run python -m app.usuarios hash)
    correr usuarios crear "$1" --rol "${2:-usuario}" --hash "$hash"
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

encendida() {
    [[ $(politica) == ALWAYS ]] || fallar "la base está apagada (make nube-encender)"
}

# Encender puede tardar más de 10 minutos, y sin --async gcloud se rinde antes.
cambiar_politica() {
    local operacion
    nube sql instances patch "$INSTANCIA" --activation-policy="$1" --async >/dev/null
    operacion=$(nube sql operations list --instance="$INSTANCIA" --filter='status!=DONE' \
        --limit=1 --format='value(name)')
    [[ -z $operacion ]] || nube sql operations wait "$operacion" --timeout=unlimited >/dev/null
}

encender() {
    echo "Encendiendo la base; puede tardar varios minutos..."
    cambiar_politica ALWAYS
    echo "Base encendida. Al terminar: make nube-apagar"
}

apagar() {
    cambiar_politica NEVER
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
    bootstrap | secretos | encender | encendida | apagar | check | imagen | datos | github) "$1" ;;
    planear | aplicar) "$1" "${2:?falta el nombre del plan}" ;;
    base-plan) base plan ;;
    base-up) base apply ;;
    app-plan) app plan ;;
    app-up) app apply ;;
    migrar) correr migrar ;;
    ingesta | evals) correr "$@" ;;
    usuario) usuario "${2:-}" "${3:-}" ;;
    usuarios) correr usuarios listar ;;
    *) fallar "orden desconocida: ${1:-ninguna} (make help)" ;;
esac
