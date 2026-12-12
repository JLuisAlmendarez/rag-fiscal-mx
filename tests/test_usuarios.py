"""Usuarios de Chainlit: hash de contraseñas (unit) y alta y entrada contra Postgres."""

from collections.abc import Iterator

import psycopg
import pytest

from app.busqueda import Conexion
from app.usuarios import (
    CONTRASENA_PRUEBA,
    MAX_FALLOS,
    USUARIOS_PRUEBA,
    Usuario,
    UsuarioError,
    autenticar,
    cifrar,
    coincide,
    crear_usuarios_prueba,
    guardar,
    guardar_hash,
    listar,
    main,
    validar_contrasena,
    validar_cuenta,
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
    ("nombre", "rol"),
    [
        ("Jluis", "usuario"),  # mayúsculas
        ("j", "usuario"),  # muy corto
        ("juan perez", "usuario"),  # espacio
        ("jluis", "jefe"),
    ],
)
def test_validar_rechaza(nombre: str, rol: str) -> None:
    with pytest.raises(UsuarioError):
        validar_cuenta(nombre, rol)


def test_validar_acepta() -> None:
    validar_cuenta("j.luis_2", "admin")
    validar_contrasena("larga-larga")
    with pytest.raises(UsuarioError):
        validar_contrasena("corta")


def test_hash_por_terminal_sin_base(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def teclear(_: str) -> str:
        return "contraseña-buena"

    def conectar(*_: object, **__: object) -> None:
        pytest.fail("no debe conectarse")

    monkeypatch.setattr("getpass.getpass", teclear)
    monkeypatch.setattr("psycopg.connect", conectar)
    assert main(["hash"]) == 0
    assert coincide("contraseña-buena", capsys.readouterr().out.strip())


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


@pytest.mark.integration
def test_alta_con_el_hash(conn: Conexion) -> None:
    guardar_hash(conn, "jluis", cifrar("contraseña-buena"), "admin")
    assert autenticar(conn, "jluis", "contraseña-buena") == Usuario("jluis", "admin")


@pytest.mark.integration
@pytest.mark.parametrize("malo", ["contraseña-en-claro", "scrypt$1$1$1$aa$bb", ""])
def test_un_hash_ajeno_no_se_guarda(conn: Conexion, malo: str) -> None:
    with pytest.raises(UsuarioError):
        guardar_hash(conn, "jluis", malo)


# --- Intentos fallidos ---------------------------------------------------------------


def _fallar(conn: Conexion, veces: int) -> None:
    for _ in range(veces):
        assert autenticar(conn, "ana", "contraseña-mala") is None


@pytest.mark.integration
def test_cinco_fallos_bloquean_aunque_luego_acierte(conn: Conexion) -> None:
    guardar(conn, "ana", "contraseña-buena")
    guardar(conn, "beto", "contraseña-buena")
    _fallar(conn, MAX_FALLOS)
    assert autenticar(conn, "ana", "contraseña-buena") is None
    assert autenticar(conn, "beto", "contraseña-buena") is not None  # solo se bloquea ana


@pytest.mark.integration
def test_entrar_bien_reinicia_la_cuenta(conn: Conexion) -> None:
    guardar(conn, "ana", "contraseña-buena")
    for _ in range(2):
        _fallar(conn, MAX_FALLOS - 1)
        assert autenticar(conn, "ana", "contraseña-buena") is not None


@pytest.mark.integration
def test_el_bloqueo_vence_y_no_se_alarga(conn: Conexion) -> None:
    guardar(conn, "ana", "contraseña-buena")
    _fallar(conn, MAX_FALLOS)
    hasta = conn.execute("SELECT bloqueado_hasta FROM usuarios WHERE nombre = 'ana'").fetchone()
    _fallar(conn, 3)
    assert (
        hasta
        == conn.execute("SELECT bloqueado_hasta FROM usuarios WHERE nombre = 'ana'").fetchone()
    )
    conn.execute("UPDATE usuarios SET bloqueado_hasta = now() - interval '1 second'")
    assert autenticar(conn, "ana", "contraseña-buena") is not None


@pytest.mark.integration
def test_cambiar_la_contrasena_desbloquea(conn: Conexion) -> None:
    guardar(conn, "ana", "contraseña-buena")
    _fallar(conn, MAX_FALLOS)
    guardar(conn, "ana", "contraseña-nueva")
    assert autenticar(conn, "ana", "contraseña-nueva") is not None
