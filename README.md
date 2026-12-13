# rag-fiscal-mx

Agente de RAG sobre el derecho fiscal federal mexicano, desplegado en Google Cloud. Contesta
en español citando el artículo o la regla de cada dato, distingue lo que dice la ley de lo
que agregan el reglamento y la RMF, y dice "no lo encontré" cuando la respuesta no está en
sus fuentes: el Código Fiscal de la Federación (CFF), la Ley del ISR (LISR), la Ley del IVA
(LIVA), sus tres reglamentos y la Resolución Miscelánea Fiscal para 2026 (RMF).

<p align="center">
  <img src="docs/img/chat.png" width="640" alt="El chat responde qué parte del aguinaldo está exenta del ISR, cita LISR 93 y RLISR 151, y muestra cada paso del agente con su tiempo y su costo">
</p>

<p align="center"><em>El chat en Cloud Run: la respuesta con sus artículos, y debajo cada paso del agente.</em></p>

> **Ramas.** `gcp` (esta) es la principal: la versión en la nube. La que corre completa con
> Docker Compose está en [`local`](https://github.com/JLuisAlmendarez/rag-fiscal-mx/tree/local),
> y la original, en el tag [`v1.0-local`](https://github.com/JLuisAlmendarez/rag-fiscal-mx/tree/v1.0-local).

## Resultados en la nube

Golden set de 35 preguntas verificables, corrido el 2026-12-12 como job de Cloud Run contra
Cloud SQL, con Claude Haiku 5.5 como modelo del agente. Pasó todos los criterios que se
midieron en esa corrida.

| Criterio de éxito | Umbral | Nube |
|---|---|---|
| **Aciertos** (valor esperado en la respuesta) | — | **33/35 (94%)** |
| Jerarquía ley / reglamento* (aproximada) | 100% | 11/11 |
| Fuera de alcance* ("no lo encontré") | 100% | 5/5 |
| Premisa falsa corregida* | 100% | 5/5 |
| Disclaimer presente* | 100% | 35/35 |
| Hit: encontró el artículo clave | ≥ 85% | 30/30 |
| Herramientas esperadas usadas | ≥ 80% | 84% |
| Llamadas a herramientas | ≤ 3 de promedio | 1.9 |
| Latencia p95 | < 20 s | 9.2 s |
| Errores | — | 0 |
| Faithfulness (DeepEval)† | ≥ 0.85 | 0.98 |
| Answer relevancy (DeepEval)† | ≥ 0.80 | 0.95 |

\* No negociables. † Medidas en local y antes de cargar la RMF, sobre 25 casos con Haiku de
juez; falta repetirlas en la nube.

| Grupo de preguntas | Aciertos | Hit |
|---|---|---|
| Brecha de vocabulario | 5/5 | 5/5 |
| Puente ley-reglamento | 5/5 | 5/5 |
| Ambiguas | 5/5 | 5/5 |
| Por número de artículo | 4/5 | 5/5 |
| Fuera de alcance | 5/5 | no aplica |
| Premisa falsa | 5/5 | 5/5 |
| RMF | 4/5 | 5/5 |

En las dos fallas (G16 y G33) el agente encontró el artículo y la respuesta trae el dato; lo
que falló es el bloque JSON que se califica, que no lo incluyó. La corrida local anterior
también dio 33/35, con un p95 de 8.1 s.

**Con 10 preguntas a la vez**, en tres rondas contra la API en Cloud Run: 30 de 30 respondidas,
en 5 a 7.5 segundos, sin pasar de las 5 conexiones a la base que tiene como tope.

**¿Vale la pena un agente?** Contra un RAG de una sola llamada, en local y con las 30
preguntas de antes de la RMF:

| | RAG con reranker | Agente |
|---|---|---|
| Aciertos (valor esperado en la respuesta) | 25/30 | **29/30** |
| Hit | 23/25 | **25/25** |

El agente también encuentra un artículo derogado que la búsqueda no trae, porque lo pide por
número en lugar de buscarlo por parecido.

## Arquitectura

```mermaid
flowchart LR
    U[Usuario] -->|login de la app| CL
    P[Otro programa] -->|IAM + usuario| API
    subgraph GCP[Google Cloud · us-central1]
        subgraph RUN[Cloud Run]
            CL[rag-chainlit<br/>chat]
            API[rag-api<br/>FastAPI]
            J[Jobs<br/>migrar · ingesta<br/>usuarios · evals]
        end
        SQL[(Cloud SQL<br/>Postgres 17 + pgvector<br/>solo IP privada)]
        SM[Secret Manager]
        GCS[Cloud Storage<br/>PDFs y resultados]
        CL & API & J -->|red privada| SQL
        SM -.-> RUN
        GCS <--> J
    end
    RUN --> LLM[Claude Haiku 5.5<br/>o GPT-6 Luna]
    RUN --> V[Voyage<br/>embeddings y rerank]
    RUN -. trazas .-> LF[Langfuse Cloud]
```

![Cloud Run con los dos servicios y los cuatro jobs activos](docs/img/cloud-run.png)

| Decisión | Por qué |
|---|---|
| Base sin IP pública | No se alcanza desde internet, y apagada no cobra una IP. Toda su administración pasa por jobs |
| Servicios de 0 a 1 instancia | Sin uso no cuestan. El máximo de 1 mantiene el tope de conexiones a la base, que es por instancia |
| Base que se enciende y se apaga | Es lo único que cobra por hora. Entre sesiones solo se paga el disco |
| OpenTofu en dos stacks | `infra/base` (red, base, secretos) casi no cambia; `infra/app` (servicios y jobs) cambia con cada versión |
| Despliegue con aprobación | GitHub Actions construye y planea; nada cambia en la nube hasta aprobarlo, y se aplica ese mismo plan |
| Imagen etiquetada con el commit | Se construye desde git, no desde la carpeta, y volver atrás es desplegar otro commit |
| Chats en memoria | Las conversaciones no se guardan en la base; se pierden al cerrar el chat o al reiniciar el servicio |

### El agente

Un grafo de LangGraph, sin LangChain:

```mermaid
flowchart TD
    S([inicio]) --> PR[preparar<br/>recorta el historial,<br/>reinicia los límites]
    PR --> A[agente<br/>el modelo decide]
    A -- pide herramientas --> H[herramientas]
    H --> A
    A -- pasaría un límite --> CE[cerrar<br/>respuesta sin herramientas]
    A -- responde --> F([fin])
    CE --> F
```

| Herramienta | Qué hace |
|---|---|
| `buscar` | Por tema: los 30 más parecidos del vector, reordenados por `rerank-3`, se queda con 5 |
| `buscar_articulo` | El texto completo de un artículo (o regla de la RMF) por número; marca los derogados |
| `reglamentacion_de` | De un artículo de ley, los artículos de reglamento que lo desarrollan |
| `reglas_de` | De un artículo de ley o reglamento, las reglas de la RMF que lo desarrollan |
| `ley_de` | De un artículo de reglamento o una regla, lo que cita como fundamento |

Las tres últimas recorren un grafo de citas entre artículos que se extrae en la ingesta: del
texto en leyes y reglamentos, y del fundamento de cada regla en la RMF. Límites por pregunta:
5 llamadas a herramientas y 0.05 USD.

- **Dos modelos a elegir:** Claude Haiku 5.5 y GPT-6 Luna, a través de una capa `llm/` propia
  con caché de prompt y costo por llamada. En el chat se elige arriba; en la API, con `modelo`.
- **RMF por regla:** un lector propio corta el PDF del DOF por su formato. Es la versión del
  28-12-2025, sin modificaciones ni anexos; el agente lo avisa cuando cita una regla.
- **Memoria por chat:** recuerda pregunta y respuesta de los últimos 6 turnos, sin los
  resultados de herramientas, para que el costo no crezca con cada turno.

## Una sesión en la nube

```bash
make nube-encender                    # enciende Cloud SQL; tarda de 10 a 13 minutos
make nube-usuario U=jluis ROL=admin   # la primera vez: crea su usuario
make nube-evals ARGS="--modos agente" # opcional: el golden set, ~6 minutos
make nube-apagar                      # al terminar; ~1 minuto, y comprueba que quedó apagada
```

El chat es la URL de `rag-chainlit` en Cloud Run. Con la base apagada la página abre, pero no
deja entrar ni preguntar.

![La instancia de Cloud SQL encendida, con 222 MB de 10 GB en uso](docs/img/cloud-sql.png)

### Trazas

Cada pregunta deja una traza en Langfuse Cloud con sus pasos, tiempo y costo, agrupada por
chat y por usuario. Las de las evals llevan su propia etiqueta.

![Lista de trazas en Langfuse: una por pregunta, con su entrada y su salida](docs/img/langfuse.png)

*Casi todas son de las evals. Las dos de arriba no tienen respuesta porque se hicieron con la
base apagada.*

## Despliegue continuo

Cada cambio de código en `gcp` corre [`despliegue.yml`](.github/workflows/despliegue.yml):

```mermaid
flowchart LR
    P[push a gcp] --> CI[CI<br/>tests, tipos, Trivy]
    CI --> PL[plan<br/>construye las imágenes<br/>y guarda el plan]
    PL --> AP{{aprobación<br/>en GitHub}}
    AP --> J[jobs<br/>imagen nueva]
    J --> M[migraciones]
    M --> S[servicios<br/>imagen nueva]
```

![El primer despliegue en GitHub Actions: CI, plan y desplegar en verde](docs/img/despliegue.png)

*El primer despliegue. Los 12 minutos incluyen la espera de la aprobación; aplicarlo tomó 3 y
medio.*

- **Sin llaves guardadas:** GitHub entra a GCP con Workload Identity Federation, que da
  credenciales de minutos y solo acepta este repo y la rama `gcp`.
- **Dos cuentas:** la que planea no puede desplegar, y la que despliega solo funciona después
  de la aprobación. Ninguna puede abrir la API al público ni escribir el estado de `infra/base`.
- **Migraciones antes que servicios:** si una falla, Chainlit y la API siguen en la versión
  anterior.
- La base tiene que estar encendida al aprobar; si no, el despliegue se detiene sin cambiar nada.

## Desplegar desde cero

Hace falta un proyecto de GCP con facturación, [uv](https://docs.astral.sh/uv/), Docker,
`gcloud` y [OpenTofu](https://opentofu.org/), además de llaves de Anthropic, OpenAI, Voyage y
Langfuse Cloud.

```bash
gcloud auth login && gcloud auth application-default login
make install env      # dependencias y .env; luego llene ahí las llaves y las variables NUBE_*
make nube-bootstrap   # APIs mínimas y el bucket del estado de OpenTofu
make nube-base-up     # red, Cloud SQL, buckets, secretos y presupuesto; pide confirmación
make nube-secretos    # sube las llaves del .env a Secret Manager
make nube-imagen      # construye las imágenes del commit actual y las sube
make nube-app-up      # despliega los jobs, crea las tablas y despliega los servicios
make nube-datos       # sube los PDFs al bucket
make nube-ingesta     # PDFs → chunks, vectores y referencias
```

Los PDFs no se versionan. Se esperan en `data/leyes/{CFF,LISR,LIVA}.pdf`,
`data/reglamentos/{RCFF,RLISR,RLIVA}.pdf` (de diputados.gob.mx) y `data/rmf/RMF_2026.pdf` (del
DOF, 28-12-2025). Repetir la ingesta sin cambios no gasta tokens.

Para desplegar desde GitHub en otro repo, cambie `repositorio_id` en `infra/base` y corra una
vez `make nube-github`, que crea los entornos y las variables. Para volver a una versión
anterior, `make nube-app-up TAG=<commit>`, con la base encendida. Una llave cambiada en Secret Manager se lee al
arrancar una instancia nueva.

## Seguridad

- **Una cuenta de servicio por pieza**, sin llaves descargables. Las de la app no tienen roles
  a nivel de proyecto, y cada una lee solo los secretos que tiene asignados.
- **Los secretos no pasan por OpenTofu:** las llaves externas se suben directo a Secret
  Manager, y la contraseña de la base es efímera y no queda en el plan ni en el estado.
- **La API pide dos cosas:** permiso de IAM para llegar a ella, y usuario y contraseña.
- **Usuarios con scrypt.** Cinco contraseñas equivocadas seguidas bloquean la cuenta 15
  minutos. Al crear un usuario, a la nube solo viaja el hash.
- **Datos personales:** RFC, CURP, correos, teléfonos, CLABE y tarjetas se enmascaran antes
  de llegar a Langfuse.
- **Límites del rol `usuario`:** 20 preguntas por hora y 0.10 USD por día. Una pregunta
  rechazada no llama al modelo.

## Control de gasto

- **Presupuesto mensual en OpenTofu**, con avisos por correo al 50% y al 80%, tanto del gasto
  real como del proyectado. Avisa, pero no corta el gasto.
- **`make nube-check`** falla si la base quedó encendida.
- **Topes en la app:** por pregunta, por usuario al día y por corrida de evals.

![El presupuesto mensual del proyecto, con sus alertas al 50 y 80 por ciento](docs/img/presupuesto.png)

## Evaluación

El golden set (`src/evals/golden.yaml`) tiene 35 preguntas en siete grupos de 5: brecha de
vocabulario, puente ley-reglamento, ambiguas, por número, fuera de alcance, premisa falsa y
RMF. Cada respuesta se comprueba con código, sin un LLM que califique, y un test revisa que
la cita de evidencia de cada caso aparezca en el texto ingerido.

```bash
make nube-evals ARGS="--modos agente"             # el agente, en la nube
make nube-evals ARGS="--modos agente --juez"      # + faithfulness y relevancia (DeepEval)
make eval-comparar                                # en local: RAG con reranker contra agente
make eval-comparar ARGS="--solo G11 G13"          # solo esos casos, para depurar
make eval-comparar ARGS="--modelo gpt-6-luna --modos agente"
make eval-busqueda                                # solo la búsqueda: vector contra reranker
```

Cada corrida escribe un CSV con una fila por caso y modo: en el bucket de datos si corrió en
la nube, y en `resultados/` si fue local.

## Calidad

```bash
make check      # ruff, formato, Pyright strict y unit tests
make test-int   # integración contra Postgres real (testcontainers)
```

En cada push, GitHub Actions corre lo anterior, revisa el formato y la validez de `infra/`, y
pasa Trivy por dependencias, secretos y configuración.

![Los cuatro jobs de CI en verde](docs/img/ci.png)

## Desarrollo local

La misma app corre en Docker, con Postgres y Langfuse propios (pide unos 4 GB de RAM libres):

```bash
make install env                 # luego pegue las llaves de los modelos en el .env
make up                          # Postgres, Chainlit, la API y Langfuse
make migrate ingest              # tablas y corpus
make usuario U=jluis ROL=admin   # su usuario
```

| Dónde | Para qué |
|---|---|
| <http://localhost:8000> | El chat |
| <http://localhost:8001/docs> | La API, con su documentación interactiva |
| <http://localhost:3000> | Langfuse |
| `make agente P="¿Qué dice el artículo 69-B del CFF?"` | El agente en la terminal, paso a paso |

```bash
curl -u jluis http://localhost:8001/query -H 'Content-Type: application/json' \
     -d '{"pregunta": "¿Cuánto del aguinaldo no paga ISR?", "modelo": "gpt-6-luna"}'
```

La API devuelve `respuesta`, `modelo`, `articulos`, `llamadas`, `costo_usd`, `latencia_s` y
`conversacion`, que se manda en la siguiente pregunta para continuar el hilo. `make` sin
argumentos lista todos los comandos.

## Estructura

```
infra/base/     OpenTofu: red, Cloud SQL, buckets, secretos, cuentas y presupuesto
infra/app/      OpenTofu: los dos servicios y los cuatro jobs de Cloud Run
scripts/        nube.sh (los comandos nube-*) y utilidades
migrations/     SQL numerado (yoyo), con rollback
src/app/        config, ingest/ (PDF → chunks y referencias), busqueda, llm/ (modelos, caché,
                precios), tools/ (las cinco herramientas), agente/ (grafo, prompt, fábrica),
                observabilidad, usuarios, limites y api (FastAPI)
src/ui/         Chainlit
src/evals/      golden set, comparación, búsqueda y el juez de DeepEval
tests/          unit e integración
docs/img/       capturas de este README
```

---

Información general; no constituye asesoría fiscal.
