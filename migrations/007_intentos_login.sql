-- 007_intentos_login: freno a quien prueba contraseñas.
-- depends: 006_rmf

-- `fallos` cuenta los intentos fallidos seguidos; al llegar al máximo (app/usuarios.py) vuelve
-- a 0 y `bloqueado_hasta` cierra la cuenta un rato. Entrar bien o cambiar la contraseña lo limpia.
ALTER TABLE usuarios
    ADD COLUMN fallos          integer NOT NULL DEFAULT 0 CHECK (fallos >= 0),
    ADD COLUMN bloqueado_hasta timestamptz;
