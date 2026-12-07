-- 004_consumo: una fila por pregunta respondida en Chainlit, para el rate limiting.
-- depends: 003_usuarios

-- Sin llave foránea a usuarios: si Chainlit corre sin login (desarrollo), el usuario es
-- USUARIO_LOCAL y no está en la tabla. Las preguntas rechazadas por límite no se guardan.
CREATE TABLE consumo (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    usuario    text NOT NULL,
    creado_en  timestamptz NOT NULL DEFAULT now(),
    costo_usd  double precision NOT NULL CHECK (costo_usd >= 0),
    llamadas   integer NOT NULL DEFAULT 0
);

CREATE INDEX consumo_usuario_fecha ON consumo (usuario, creado_en);
