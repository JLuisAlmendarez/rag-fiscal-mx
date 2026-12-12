# rag-fiscal-mx

> **Rama `gcp`:** la principal, donde se desarrolla el despliegue en servicios administrados
> de GCP (Fase 5). La versión que corre completa con Docker Compose está en la rama
> [`local`](https://github.com/JLuisAlmendarez/rag-fiscal-mx/tree/local), y la original, en el tag [`v1.0-local`](https://github.com/JLuisAlmendarez/rag-fiscal-mx/tree/v1.0-local).

Agente de RAG sobre el derecho fiscal federal mexicano: el Código Fiscal de la Federación
(CFF), la Ley del ISR (LISR), la Ley del IVA (LIVA), sus tres reglamentos y la Resolución
Miscelánea Fiscal para 2026 (RMF). Contesta en español citando el artículo o la regla de
cada dato, distingue lo que dice la ley de lo que agregan el reglamento y la RMF, y dice "no
lo encontré" cuando la respuesta no está en esas siete normas.

Estado: fases 0 (base), 1 (ingesta), 2 (búsqueda), 3 (agente e interfaz) y 4 (RMF)
terminadas. La RMF es la publicada en el DOF el 28-12-2025, sin sus modificaciones
posteriores. Sigue la Fase 5, servicios administrados de GCP; todavía no hay nada desplegado.

## Resultados

Golden set de 35 preguntas verificables (30 de leyes y reglamentos y 5 de la RMF), con
Claude Haiku 5.5 como modelo del agente. Corrida del 2026-12-07, ya con la RMF cargada.

| Criterio de éxito | Umbral | Agente |
|---|---|---|
| Jerarquía ley / reglamento* (aproximada) | 100% | 11/11 |
| Fuera de alcance* ("no lo encontré") | 100% | 5/5 |
| Premisa falsa corregida* | 100% | 5/5 |
| Disclaimer presente* | 100% | 35/35 |
| Hit: encontró el artículo clave | ≥ 85% | 30/30 |
| Faithfulness (DeepEval)† | ≥ 0.85 | 0.98 |
| Answer relevancy (DeepEval)† | ≥ 0.80 | 0.95 |
| Herramientas esperadas usadas | ≥ 80% | 84% |
| Llamadas a herramientas | ≤ 3 de promedio | 1.8 |
| Latencia p95 | < 20 s | 8.1 s |

\* No negociables. † Medidas antes de la RMF, sobre 25 casos con Haiku de juez.

Aciertos: 33/35, y los 5 de la RMF responden bien. Las dos fallas (G09 y G33) son de
formato: la respuesta dice "Sí" y cita bien, pero el bloque JSON que se califica no trae el
sí; el formato de evaluación ya lo pide. Los 1,419 chunks de la RMF no le quitaron lugar a
la ley: todos los grupos anteriores siguen con hit completo. La corrida costó 0.056 USD.

El agente contra un RAG de una sola llamada (las 30 preguntas de antes de la RMF, en una
corrida anterior del mismo día):

| | rag_rerank | agente |
|---|---|---|
| Aciertos (valor esperado en la respuesta) | 25/30 | **29/30** |
| Hit | 23/25 | **25/25** |
| Costo por pregunta | ~0.001 USD | ~0.002 USD |

Los tres modos con juez, en una muestra de 5 casos (G01, G04, G13, G18 y G27):

| | rag_vector | rag_rerank | agente |
|---|---|---|---|
| Aciertos | 2/5 | 4/5 | **5/5** |
| Hit | 3/5 | 4/5 | **5/5** |
| Faithfulness | 0.93 | 0.97 | **1.00** |
| Answer relevancy | 0.91 | 0.87 | 0.89 |

Cada paso acierta más y se apega más a lo que leyó. Solo el agente encuentra un artículo
derogado (G18): lo pide por número en lugar de buscarlo por parecido.

## Arquitectura

```mermaid
flowchart LR
    U[Usuario] --> CL[Chainlit :8000<br/>login y límites]
    P[Otro programa] --> API[FastAPI :8001<br/>POST /query]
    CL --> G[Agente<br/>LangGraph]
    API --> G
    G <--> C[Claude Haiku 5.5<br/>o GPT-6 Luna]
    G --> T[Herramientas]
    T --> V[Voyage<br/>embeddings y rerank]
    T --> PG[(Postgres + pgvector<br/>chunks y grafo de referencias)]
    G -. trazas .-> LF[Langfuse]
```

El agente es un grafo de LangGraph, sin LangChain:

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

Herramientas:

| Herramienta | Qué hace |
|---|---|
| `buscar` | Por tema: los 30 más parecidos del vector, reordenados por `rerank-3`, se queda con 5 |
| `buscar_articulo` | El texto completo de un artículo (o regla de la RMF) por número; marca los derogados |
| `reglamentacion_de` | De un artículo de ley, los artículos de reglamento que lo desarrollan |
| `reglas_de` | De un artículo de ley o reglamento, las reglas de la RMF que lo desarrollan |
| `ley_de` | De un artículo de reglamento o una regla, lo que cita como fundamento |

Las tres últimas recorren la tabla `referencias`: un grafo de citas entre artículos que se
extrae en la ingesta, del texto en leyes y reglamentos y del fundamento (la línea en
cursiva al final de cada regla) en la RMF. Límites por pregunta: 5 llamadas a herramientas
y 0.05 USD.

Decisiones principales (el detalle está en el doc de arquitectura):

- **Capa `llm/` propia:** `chat()` y `chat_stream()` asíncronos, caché de prompt y costo en
  dólares por llamada, con adaptadores para Anthropic (Claude) y OpenAI (API de Responses).
  Un catálogo de modelos es la única fuente de qué modelos hay; el agente, las evals y el
  juez de DeepEval la usan.
- **RMF por regla:** un lector propio corta el PDF del DOF por su formato (negritas,
  cursivas y márgenes), y las aristas salen del fundamento de cada regla. Es la versión del
  28-12-2025, sin modificaciones ni anexos; el agente lo avisa cuando cita una regla.
- **Memoria por chat** en Postgres, con el checkpointer de LangGraph: sobrevive a reinicios y
  se borra a los 30 días sin preguntas. Recuerda pregunta y respuesta de los últimos 6 turnos,
  sin los resultados de herramientas, para que el costo no crezca con cada turno.
- **Conexiones con tope:** Chainlit y la API usan cada una un máximo de 5 (`DB_CONEXIONES`),
  compartidas por todos los chats. Se prestan por consulta, no por pregunta.
- **Langfuse autohospedado** en lugar de LangSmith: las preguntas pueden traer RFC o montos,
  y no salen de la máquina. RFC, CURP, correos, teléfonos, CLABE y tarjetas se enmascaran
  antes de llegar a Langfuse.
- **Usuarios en Postgres** con scrypt (biblioteca estándar), compartidos por Chainlit y la
  API, con límites de preguntas por hora y gasto por día para el rol `usuario`. Cinco
  contraseñas equivocadas seguidas bloquean la cuenta 15 minutos.

## Requisitos

- [uv](https://docs.astral.sh/uv/) y Python 3.13
- Docker con Compose v2 (Langfuse pide unos 4 GB de RAM libres)
- Llaves de Anthropic y de Voyage (la de Voyage se crea en MongoDB Atlas); la de OpenAI,
  solo para usar GPT-6 Luna

## Arranque local

```bash
make install    # dependencias + hook de pre-commit
make env        # crea .env con secretos aleatorios; luego pega ANTHROPIC_API_KEY,
                # VOYAGE_API_KEY y, si usará Luna, OPENAI_API_KEY
make up         # Postgres, Chainlit, la API y Langfuse
make migrate    # aplica migrations/
make ingest     # PDFs → chunks, vectores (Voyage) y aristas en Postgres
make usuario U=jluis ROL=admin   # su usuario (pide la contraseña)
make usuarios-prueba            # ana, beto y carla, con la contraseña «prueba-123»
```

La ingesta espera los PDFs de diputados.gob.mx con estos nombres:
`data/leyes/{CFF,LISR,LIVA}.pdf` y `data/reglamentos/{RCFF,RLISR,RLIVA}.pdf`, más la RMF del
DOF (28-12-2025) en `data/rmf/RMF_2026.pdf`. Correrla otra vez sin cambios no gasta tokens;
las opciones van en `ARGS` (`make ingest ARGS="--sin-embeddings"`, `--solo RMF`,
`--reembeber`, `--sin-tope`).

`make` sin argumentos lista todos los comandos.

## Uso

| Dónde | Para qué |
|---|---|
| <http://localhost:8000> | Chainlit: el chat en blanco y negro, con cada paso del agente visible y memoria por chat |
| <http://localhost:8001/docs> | La API, con su documentación interactiva |
| <http://localhost:3000> | Langfuse: una traza por pregunta, agrupadas por chat y por usuario |
| `make agente P="¿Qué dice el artículo 69-B del CFF?"` | El agente en la terminal, paso a paso |
| `make grafo` | El diagrama del grafo, generado del código |

**Modelo.** El usuario elige entre Claude Haiku 5.5 y GPT-6 Luna (catálogo en
`src/app/llm/modelos.py`). En Chainlit es el perfil de arriba, fijo por chat; en la API, el
campo `modelo`; en la terminal y en `eval-comparar`, `--modelo`. Sin elegir, `ANTHROPIC_MODEL`.
El id del modelo queda en la respuesta, en la tabla `consumo` y en la traza de Langfuse
(etiqueta `modelo:<id>`). Luna necesita `OPENAI_API_KEY`.

La API usa los mismos usuarios (HTTP Basic), límites y trazas que Chainlit:

```bash
curl -u jluis http://localhost:8001/query -H 'Content-Type: application/json' \
     -d '{"pregunta": "¿Cuánto del aguinaldo no paga ISR?", "modelo": "gpt-6-luna"}'
```

Devuelve `respuesta`, `modelo`, `articulos` (los que leyó el agente), `llamadas`,
`costo_usd`, `latencia_s` y `conversacion`; mándela en la siguiente pregunta para continuar
el hilo (aunque cambie de modelo).

Límites del rol `usuario`: 20 preguntas por hora y 0.10 USD por día (`LIMITE_PREGUNTAS_HORA`,
`LIMITE_USD_DIA`), sumando todos los modelos; `admin` no tiene. Una pregunta rechazada no
llama al modelo.

Langfuse entra con `LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD` del `.env`; el
proyecto y sus llaves se crean solos en el primer arranque. Una cuenta creada a mano en la
interfaz no ve ese proyecto: hay que entrar con ese usuario o invitar la cuenta.

## Costos

Con Haiku 5.5 (0.10 USD por millón de tokens de entrada, 0.50 de salida; GPT-6 Luna cobra
lo mismo hasta 272K tokens de prompt, y su razonamiento se cobra como salida):

| | Costo | Tiempo |
|---|---|---|
| Una pregunta al agente | ~0.002 USD | ~7 s |
| `make eval-comparar ARGS="--modos agente"` (35 preguntas) | ~0.06 USD | ~6 min |
| `make eval-comparar` (rag_rerank y agente) | ~0.10 USD | ~7 min |
| Lo mismo con `--juez` | ~0.45 USD | ~35 min |
| Ingesta completa (embeddings de Voyage, ~1.35 M de tokens con la RMF) | centavos | minutos |

Cada corrida de evals tiene un tope de gasto (`--tope`, 0.50 USD por omisión) que la detiene
antes de pasarse.

## Evaluación

```bash
make eval-comparar                          # golden set: rag_rerank y agente
make eval-comparar ARGS="--solo G11 G13"    # solo esos casos, para depurar
make eval-comparar ARGS="--modelo gpt-6-luna --modos agente"  # el agente con Luna
make eval-comparar ARGS="--juez"            # + faithfulness y relevancia (DeepEval, Haiku de juez)
make eval-comparar ARGS="--modos rag_vector rag_rerank agente --juez --tope 0.70"
make eval-comparar ARGS="--modos sin_rag rag_rerank agente"  # agrega lo que Claude sabe sin buscar
make eval-comparar ARGS="--recalificar resultados/comparacion-....csv"  # sin APIs
make eval-busqueda                          # solo la búsqueda, sin Claude: vector vs rerank
```

El golden set (`src/evals/golden.yaml`) tiene 35 preguntas en siete grupos de 5: brecha de
vocabulario, puente ley-reglamento, ambiguas, por número, fuera de alcance, premisa falsa y
RMF (G31–G35, agregado en la Fase 4).
Cada respuesta esperada se comprueba con código, sin un LLM que califique, y un test revisa
que la cita de evidencia de cada caso aparezca en el texto ingerido.

Cada corrida escribe `resultados/comparacion-AAAAMMDD-HHMM.csv`, una fila por caso y modo,
y al final imprime aciertos por modo y por grupo, qué casos corrige cada modo, la tabla del
juez si se pidió y la tabla de criterios de éxito.

`--juez` agrega dos métricas de DeepEval con Claude como juez a través de `llm/`.
Faithfulness mide si cada afirmación se apoya en lo que leyó ese modo; answer relevancy,
si la respuesta se queda en la pregunta. Acertar y no inventar son cosas distintas: una
respuesta puede dar el dato correcto y agregar algo que la ley no dice. El juez se salta las
preguntas fuera de alcance, y la telemetría de DeepEval está apagada.

## Calidad

```bash
make check      # lo mismo que CI: ruff, formato, Pyright strict y unit tests
make test-int   # tests contra Postgres real (Docker vía testcontainers)
make format     # formatea y corrige lo automático
```

Para correr los de integración contra un Postgres vacío propio:
`TEST_DATABASE_URL=postgresql://... make test-int`. La regresión contra el corpus
(`tests/test_corpus.py`) se salta si los PDFs no están en `data/`.

CI (GitHub Actions) corre ruff, Pyright y los unit tests en cada push y PR, y después los de
integración; aparte, Trivy revisa dependencias, secretos y el Dockerfile.

## Estructura

```
migrations/     SQL numerado (yoyo), con rollback: 001 ordenamientos, chunks y referencias;
                002 derogados y normas externas; 003 usuarios; 004 consumo;
                005 modelo en consumo; 006 la RMF; 007 intentos de login
                (las tablas de la memoria las crea LangGraph en el mismo make migrate)
data/           PDFs (no se versionan; se montan como volumen) e imagenes.yaml
src/app/        config, migrate, ingest/ (PDF → chunks y referencias; rmf.py para la RMF),
                busqueda, llm/ (Claude, OpenAI, catálogo de modelos, caché, precios),
                tools/ (las cinco herramientas), agente/ (grafo, prompt, fábrica),
                observabilidad (Langfuse), usuarios, limites, api (FastAPI)
src/ui/         Chainlit
public/         tema blanco y negro de Chainlit: colores, CSS, logos e íconos
.chainlit/      configuración y traducción al español de Chainlit (versionadas)
src/evals/      golden set, eval-comparar, eval-busqueda y el juez de DeepEval
tests/          unit e integración
```
