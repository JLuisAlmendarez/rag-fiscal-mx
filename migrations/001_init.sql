-- 001_init: ordenamientos, chunks y referencias.
-- Los chunks guardan texto, vector y tsvector para la búsqueda híbrida.
-- Las referencias son las aristas del grafo reglamento → ley.

CREATE EXTENSION IF NOT EXISTS vector;

-- Catálogo de los seis ordenamientos (la RMF se agrega en la fase 5).
CREATE TABLE ordenamientos (
    clave             text PRIMARY KEY,                 -- 'CFF', 'RLISR', ...
    nombre            text NOT NULL,
    nivel             text NOT NULL CHECK (nivel IN ('ley', 'reglamento', 'rmf')),
    reglamenta_a      text REFERENCES ordenamientos (clave),
    publicacion_dof   date NOT NULL,
    ultima_reforma    date,                             -- se toma del PDF al ingestar
    CHECK ((nivel = 'ley') = (reglamenta_a IS NULL)),
    UNIQUE (clave, nivel)                               -- permite que chunks valide su nivel
);

INSERT INTO ordenamientos (clave, nombre, nivel, reglamenta_a, publicacion_dof) VALUES
    ('CFF',   'Código Fiscal de la Federación',                  'ley',        NULL,   '1981-12-31'),
    ('LISR',  'Ley del Impuesto sobre la Renta',                 'ley',        NULL,   '2013-12-11'),
    ('LIVA',  'Ley del Impuesto al Valor Agregado',              'ley',        NULL,   '1978-12-29'),
    ('RCFF',  'Reglamento del Código Fiscal de la Federación',   'reglamento', 'CFF',  '2014-04-02'),
    ('RLISR', 'Reglamento de la Ley del Impuesto sobre la Renta', 'reglamento', 'LISR', '2015-10-08'),
    ('RLIVA', 'Reglamento de la Ley del Impuesto al Valor Agregado', 'reglamento', 'LIVA', '2006-12-04');

-- Un chunk por artículo; un artículo largo se parte en varias partes (por fracciones).
CREATE TABLE chunks (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ordenamiento     text NOT NULL,
    nivel            text NOT NULL,                     -- copia del nivel, para filtrar sin join
    titulo           text,
    capitulo         text,
    articulo         text NOT NULL,                     -- '1o', '3o Bis', '32-F'
    parte            smallint NOT NULL DEFAULT 0,       -- 0 si el artículo cabe en un chunk
    encabezado       text NOT NULL,                     -- 'RLISR › Título II › Artículo 37'
    texto            text NOT NULL,
    embedding        vector(1024),
    tsv              tsvector GENERATED ALWAYS AS (to_tsvector('spanish', texto)) STORED,
    ultima_reforma   date,
    hash             text NOT NULL,                     -- sha256 del texto, para reingestar solo lo que cambió
    creado_en        timestamptz NOT NULL DEFAULT now(),
    UNIQUE (ordenamiento, articulo, parte),
    FOREIGN KEY (ordenamiento, nivel) REFERENCES ordenamientos (clave, nivel)
);

CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX chunks_ordenamiento_articulo ON chunks (ordenamiento, articulo);

-- Aristas del grafo: "para los efectos del artículo 27 de la Ley" en RLISR 37 → LISR 27.
CREATE TABLE referencias (
    id                     bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    origen_ordenamiento    text NOT NULL REFERENCES ordenamientos (clave),
    origen_articulo        text NOT NULL,
    destino_ordenamiento   text NOT NULL REFERENCES ordenamientos (clave),
    destino_articulo       text NOT NULL,
    frase                  text NOT NULL,               -- la frase original que generó la arista
    UNIQUE (origen_ordenamiento, origen_articulo, destino_ordenamiento, destino_articulo, frase)
);

CREATE INDEX referencias_origen ON referencias (origen_ordenamiento, origen_articulo);
CREATE INDEX referencias_destino ON referencias (destino_ordenamiento, destino_articulo);
