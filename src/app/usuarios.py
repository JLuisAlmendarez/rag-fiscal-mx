"""Usuarios de Chainlit: alta, cambio de contraseña y verificación al entrar.

Uso:
    make usuario U=jluis ROL=admin   (pide la contraseña dos veces; si existe, la cambia)
    make usuarios-prueba             (ana, beto y carla, contraseña "prueba-123")
    make usuarios                    (lista quién existe)
    make usuario-hash                (pide la contraseña e imprime solo su hash)

Para la nube, la contraseña no sale de esta máquina: se manda el hash de `usuario-hash` con
`python -m app.usuarios crear jluis --rol admin --hash 'scrypt$…'`.

Las contraseñas se guardan como hash de scrypt (de la biblioteca estándar) con una sal
aleatoria por usuario. El nombre de cada usuario es también su `user_id` en Langfuse.

Tras `MAX_FALLOS` contraseñas equivocadas seguidas, la cuenta no acepta ninguna durante
`BLOQUEO_MIN` minutos. Volver a crear el usuario la desbloquea.
"""

import argparse
import getpass
import hashlib
import hmac
import re
import secrets
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, LiteralString, cast

import psycopg

from app.config import get_settings
from app.postgres import Consultas

type Rol = Literal["admin", "usuario"]
ROLES: tuple[Rol, ...] = ("admin", "usuario")

USUARIOS_PRUEBA = ("ana", "beto", "carla")
CONTRASENA_PRUEBA = "prueba-123"  # genérica a propósito: son cuentas para probar
MINIMO_CARACTERES = 8
MAX_FALLOS = 5
BLOQUEO_MIN = 15

# Parámetros de scrypt (los recomendados por OWASP para scrypt): ~50 ms por intento.
_N, _R, _P = 2**15, 8, 1


class UsuarioError(Exception):
    """Nombre, contraseña o rol inválidos."""


@dataclass(frozen=True)
class Usuario:
    nombre: str
    rol: Rol


def cifrar(contrasena: str, sal: bytes | None = None) -> str:
    """'scrypt$N$r$p$sal$hash', todo lo necesario para verificar después."""
    sal = sal or secrets.token_bytes(16)
    derivada = hashlib.scrypt(
        contrasena.encode(), salt=sal, n=_N, r=_R, p=_P, maxmem=64 * 1024 * 1024
    )
    return f"scrypt${_N}${_R}${_P}${sal.hex()}${derivada.hex()}"


def coincide(contrasena: str, guardado: str) -> bool:
    try:
        algoritmo, n, r, p, sal, esperado = guardado.split("$")
    except ValueError:
        return False
    if algoritmo != "scrypt":
        return False
    derivada = hashlib.scrypt(
        contrasena.encode(),
        salt=bytes.fromhex(sal),
        n=int(n),
        r=int(r),
        p=int(p),
        maxmem=64 * 1024 * 1024,
    )
    return hmac.compare_digest(derivada.hex(), esperado)  # tiempo constante


# Para un nombre que no existe se verifica contra este hash de todos modos: así tarda lo
# mismo que con uno que existe y la respuesta no revela qué nombres hay.
_HASH_FALSO = cifrar(secrets.token_urlsafe(16))


# La misma regla que el CHECK de la tabla (migrations/003_usuarios.sql).
_NOMBRE = re.compile(r"[a-z0-9][a-z0-9._-]{1,31}")
# Solo hashes hechos con `cifrar` y sus parámetros: 16 bytes de sal y 64 de hash.
_HASH = re.compile(rf"scrypt\${_N}\${_R}\${_P}\$[0-9a-f]{{32}}\$[0-9a-f]{{128}}")


def validar_contrasena(contrasena: str) -> None:
    if len(contrasena) < MINIMO_CARACTERES:
        raise UsuarioError(f"La contraseña debe tener al menos {MINIMO_CARACTERES} caracteres.")


def validar_cuenta(nombre: str, rol: str) -> None:
    if not _NOMBRE.fullmatch(nombre):
        raise UsuarioError(
            "El nombre va en minúsculas, de 2 a 32 caracteres: letras, números, . _ -"
        )
    if rol not in ROLES:
        raise UsuarioError(f"El rol debe ser uno de {', '.join(ROLES)}.")


def guardar(conn: Consultas, nombre: str, contrasena: str, rol: Rol = "usuario") -> None:
    """Crea el usuario o, si ya existe, le cambia contraseña y rol (y lo reactiva)."""
    validar_contrasena(contrasena)
    guardar_hash(conn, nombre, cifrar(contrasena), rol)


def guardar_hash(conn: Consultas, nombre: str, hash_: str, rol: Rol = "usuario") -> None:
    """Como `guardar`, con el hash ya calculado en otra máquina."""
    validar_cuenta(nombre, rol)
    if not _HASH.fullmatch(hash_):
        raise UsuarioError("El hash no tiene la forma que imprime `make usuario-hash`.")
    conn.execute(
        """
        INSERT INTO usuarios (nombre, hash, rol) VALUES (%(n)s, %(h)s, %(r)s)
        ON CONFLICT (nombre) DO UPDATE
            SET hash = EXCLUDED.hash, rol = EXCLUDED.rol, activo = true, cambiado_en = now(),
                fallos = 0, bloqueado_hasta = NULL
        """,
        {"n": nombre, "h": hash_, "r": rol},
    )


# La cuenta se hace en la misma instrucción: dos fallos a la vez no se pisan. Un fallo con la
# cuenta ya bloqueada no alarga el bloqueo.
_FALLO: LiteralString = """
UPDATE usuarios
SET fallos = CASE WHEN fallos + 1 >= %(max)s THEN 0 ELSE fallos + 1 END,
    bloqueado_hasta =
        CASE WHEN fallos + 1 >= %(max)s THEN now() + make_interval(mins => %(min)s) END
WHERE nombre = %(n)s AND coalesce(bloqueado_hasta <= now(), true)
"""


def autenticar(conn: Consultas, nombre: str, contrasena: str) -> Usuario | None:
    """El usuario si existe, está activo, no está bloqueado y la contraseña es la suya."""
    nombre = nombre.strip().lower()
    fila = conn.execute(
        "SELECT hash, rol, activo, coalesce(bloqueado_hasta > now(), false), fallos "
        "FROM usuarios WHERE nombre = %(n)s",
        {"n": nombre},
    ).fetchone()
    if fila is None:
        coincide(contrasena, _HASH_FALSO)
        return None
    guardado, rol, activo, bloqueado, fallos = fila
    # Se comprueba aunque esté bloqueada, para tardar lo mismo: ni el bloqueo se nota.
    correcta = coincide(contrasena, str(guardado))
    if bloqueado or not activo:
        return None
    if not correcta:
        conn.execute(_FALLO, {"n": nombre, "max": MAX_FALLOS, "min": BLOQUEO_MIN})
        return None
    if fallos:
        conn.execute("UPDATE usuarios SET fallos = 0 WHERE nombre = %(n)s", {"n": nombre})
    return Usuario(nombre, cast("Rol", rol))


def listar(conn: Consultas) -> list[tuple[str, str, bool]]:
    filas = conn.execute("SELECT nombre, rol, activo FROM usuarios ORDER BY nombre").fetchall()
    return [(str(n), str(r), bool(a)) for n, r, a in filas]


def crear_usuarios_prueba(conn: Consultas) -> list[str]:
    for nombre in USUARIOS_PRUEBA:
        guardar(conn, nombre, CONTRASENA_PRUEBA, "usuario")
    return list(USUARIOS_PRUEBA)


# --- Línea de comandos -------------------------------------------------------------


def _pedir_contrasena() -> str:
    primera = getpass.getpass("Contraseña: ")
    if getpass.getpass("Repítela: ") != primera:
        raise UsuarioError("Las contraseñas no coinciden.")
    return primera


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.usuarios", description=__doc__)
    sub = parser.add_subparsers(dest="accion", required=True)
    crear = sub.add_parser("crear", help="crea un usuario o le cambia la contraseña")
    crear.add_argument("nombre")
    crear.add_argument("--rol", choices=ROLES, default="usuario")
    crear.add_argument("--hash", help="el hash de `hash`, en vez de pedir la contraseña")
    sub.add_parser("hash", help="pide una contraseña e imprime su hash, sin tocar la base")
    sub.add_parser("prueba", help=f"crea {', '.join(USUARIOS_PRUEBA)} (contraseña genérica)")
    sub.add_parser("listar", help="lista los usuarios")
    args = parser.parse_args(argv)

    try:
        if args.accion == "hash":
            contrasena = _pedir_contrasena()
            validar_contrasena(contrasena)
            print(cifrar(contrasena))
            return 0
        with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
            if args.accion == "crear":
                if args.hash:
                    guardar_hash(conn, args.nombre, args.hash, args.rol)
                else:
                    guardar(conn, args.nombre, _pedir_contrasena(), args.rol)
                print(f"Listo: {args.nombre} ({args.rol}).")
            elif args.accion == "prueba":
                nombres = crear_usuarios_prueba(conn)
                print(f"Listo: {', '.join(nombres)} con contraseña «{CONTRASENA_PRUEBA}».")
            else:
                for nombre, rol, activo in listar(conn):
                    print(f"{nombre:20} {rol:8} {'' if activo else '(inactivo)'}")
    except UsuarioError as e:
        print(e, file=sys.stderr)
        return 1
    except psycopg.errors.UndefinedTable:
        print("Falta la tabla usuarios: corre `make migrate`.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
