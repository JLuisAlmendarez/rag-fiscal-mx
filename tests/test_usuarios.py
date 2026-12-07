"""Usuarios de Chainlit: hash de contraseñas (unit) y alta y entrada contra Postgres."""

from collections.abc import Iterator

import psycopg
import pytest

from app.busqueda import Conexion
from app.usuarios import (
    CONTRASENA_PRUEBA,
    USUARIOS_PRUEBA,
    Usuario,
    UsuarioError,
    autenticar,
    cifrar,
    coincide,
    crear_usuarios_prueba,
    guardar,
    listar,
    validar,
)

# --- Hash ---------------------------------------------------------------------------


def test_cifrar_y_comprobar() -> None:
    guardado = cifrar("una-contraseña")
    assert guardado.startswith("scrypt$")
    assert "una-contraseña" not in guardado
    assert coincide("una-contraseña", guardado)
    assert not coincide("otra-contraseña", guardado)


def test_la_sal_cambia_el_hash() -> None:
    # La misma contraseña en dos usuarios no deja el mismo hash en la tabla.
    assert cifrar("igual-igual") != cifrar("igual-igual")


@pytest.mark.parametrize("guardado", ["", "texto-plano", "bcrypt$1$2$3$aa$bb", "scrypt$x"])
def test_un_hash_raro_no_deja_entrar(guardado: str) -> None:
    assert not coincide("lo-que-sea", guardado)


@pytest.mark.parametrize(
    ("nombre", "contrasena", "rol"),
    [
        ("Jluis", "larga-larga", "usuario"),  # mayúsculas
        ("j", "larga-larga", "usuario"),  # muy corto
        ("juan perez", "larga-larga", "usuario"),  # espacio
        ("jluis", "corta", "usuario"),
        ("jluis", "larga-larga", "jefe"),
    ],
)
def test_validar_rechaza(nombre: str, contrasena: str, rol: str) -> None:
    with pytest.raises(UsuarioError):
        validar(nombre, contrasena, rol)


def test_validar_acepta() -> None:
    validar("j.luis_2", "larga-larga", "admin")


# --- Contra Postgres ----------------------------------------------------------------


@pytest.fixture
def conn(url_migrada: str) -> Iterator[Conexion]:
    with psycopg.connect(url_migrada) as c:
        yield c
        c.rollback()  # cada test deja la tabla como estaba


@pytest.mark.integration
def test_alta_y_entrada(conn: Conexion) -> None:
    guardar(conn, "jluis", "contraseña-buena", "admin")
    assert autenticar(conn, "jluis", "contraseña-buena") == Usuario("jluis", "admin")
    assert autenticar(conn, " JLuis ", "contraseña-buena") == Usuario("jluis", "admin")
    assert autenticar(conn, "jluis", "contraseña-mala") is None
    assert autenticar(conn, "nadie", "contraseña-buena") is None


@pytest.mark.integration
def test_guardar_otra_vez_cambia_la_contrasena(conn: Conexion) -> None:
    guardar(conn, "beto", "la-primera-1")
    guardar(conn, "beto", "la-segunda-2", "admin")
    assert autenticar(conn, "beto", "la-primera-1") is None
    assert autenticar(conn, "beto", "la-segunda-2") == Usuario("beto", "admin")


@pytest.mark.integration
def test_un_usuario_inactivo_no_entra(conn: Conexion) -> None:
    guardar(conn, "carla", "contraseña-buena")
    conn.execute("UPDATE usuarios SET activo = false WHERE nombre = 'carla'")
    assert autenticar(conn, "carla", "contraseña-buena") is None


@pytest.mark.integration
def test_la_tabla_tambien_valida(conn: Conexion) -> None:
    # Aunque alguien inserte a mano: el CHECK de la migración rechaza nombre y rol raros.
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("INSERT INTO usuarios (nombre, hash, rol) VALUES ('X Y', 'h', 'usuario')")


@pytest.mark.integration
def test_usuarios_de_prueba(conn: Conexion) -> None:
    assert crear_usuarios_prueba(conn) == list(USUARIOS_PRUEBA)
    crear_usuarios_prueba(conn)  # dos veces: no falla, solo vuelve a poner la contraseña
    nombres = {n for n, _, _ in listar(conn)}
    assert set(USUARIOS_PRUEBA) <= nombres
    assert all(autenticar(conn, n, CONTRASENA_PRUEBA) for n in USUARIOS_PRUEBA)
