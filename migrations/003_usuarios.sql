-- 003_usuarios: quién puede entrar a Chainlit.
-- depends: 002_derogados_y_externas

-- La contraseña nunca se guarda: solo su hash con scrypt y su sal (ver app/usuarios.py).
-- `rol`: admin (el dueño) o usuario (pruebas e invitados); el rate limiting lo usará.
CREATE TABLE usuarios (
    nombre      text PRIMARY KEY CHECK (nombre ~ '^[a-z0-9][a-z0-9._-]{1,31}$'),
    hash        text NOT NULL,
    rol         text NOT NULL DEFAULT 'usuario' CHECK (rol IN ('admin', 'usuario')),
    activo      boolean NOT NULL DEFAULT true,
    creado_en   timestamptz NOT NULL DEFAULT now(),
    cambiado_en timestamptz NOT NULL DEFAULT now()
);
