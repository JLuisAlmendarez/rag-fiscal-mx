"""Usuarios de Chainlit: alta, cambio de contraseña y verificación al entrar.

Uso:
    make usuario U=jluis ROL=admin   (pide la contraseña dos veces; si existe, la cambia)
    make usuarios-prueba             (ana, beto y carla, contraseña "prueba-123")
    make usuarios                    (lista quién existe)

Las contraseñas se guardan como hash de scrypt (de la biblioteca estándar) con una sal
aleatoria por usuario. El nombre de cada usuario es también su `user_id` en Langfuse.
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
from typing import Literal, cast

import psycopg

from app.busqueda import Conexion
from app.config import get_settings

type Rol = Literal["admin", "usuario"]
ROLES: tuple[Rol, ...] = ("admin", "usuario")

USUARIOS_PRUEBA = ("ana", "beto", "carla")
CONTRASENA_PRUEBA = "prueba-123"  # genérica a propósito: son cuentas para probar
MINIMO_CARACTERES = 8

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


def validar(nombre: str, contrasena: str, rol: str) -> None:
    if not _NOMBRE.fullmatch(nombre):
        raise UsuarioError(
            "El nombre va en minúsculas, de 2 a 32 caracteres: letras, números, . _ -"
        )
    if len(contrasena) < MINIMO_CARACTERES:
        raise UsuarioError(f"La contraseña debe tener al menos {MINIMO_CARACTERES} caracteres.")
    if rol not in ROLES:
        raise UsuarioError(f"El rol debe ser uno de {', '.join(ROLES)}.")


def guardar(conn: Conexion, nombre: str, contrasena: str, rol: Rol = "usuario") -> None:
    """Crea el usuario o, si ya existe, le cambia contraseña y rol (y lo reactiva)."""
    validar(nombre, contrasena, rol)
    conn.execute(
        """
        INSERT INTO usuarios (nombre, hash, rol) VALUES (%(n)s, %(h)s, %(r)s)
        ON CONFLICT (nombre) DO UPDATE
            SET hash = EXCLUDED.hash, rol = EXCLUDED.rol, activo = true, cambiado_en = now()
        """,
        {"n": nombre, "h": cifrar(contrasena), "r": rol},
    )


def autenticar(conn: Conexion, nombre: str, contrasena: str) -> Usuario | None:
    """El usuario si el nombre existe, está activo y la contraseña es la suya; si no, None."""
    fila = conn.execute(
        "SELECT hash, rol, activo FROM usuarios WHERE nombre = %(n)s",
        {"n": nombre.strip().lower()},
    ).fetchone()
    if fila is None:
        coincide(contrasena, _HASH_FALSO)
        return None
    guardado, rol, activo = str(fila[0]), str(fila[1]), bool(fila[2])
    if not coincide(contrasena, guardado) or not activo:
        return None
    return Usuario(nombre.strip().lower(), cast("Rol", rol))


def listar(conn: Conexion) -> list[tuple[str, str, bool]]:
    filas = conn.execute("SELECT nombre, rol, activo FROM usuarios ORDER BY nombre").fetchall()
    return [(str(n), str(r), bool(a)) for n, r, a in filas]


def crear_usuarios_prueba(conn: Conexion) -> list[str]:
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
    sub.add_parser("prueba", help=f"crea {', '.join(USUARIOS_PRUEBA)} (contraseña genérica)")
    sub.add_parser("listar", help="lista los usuarios")
    args = parser.parse_args(argv)

    try:
        with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
            if args.accion == "crear":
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
