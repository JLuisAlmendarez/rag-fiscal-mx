"""Lo común a las herramientas del agente."""

from collections.abc import Awaitable, Callable

# Una herramienta ejecutable: recibe los argumentos que pidió el modelo y regresa texto.
type Ejecutor = Callable[[dict[str, object]], Awaitable[str]]


class HerramientaError(Exception):
    """Falla recuperable: se le informa al modelo como resultado con error y el grafo sigue.

    Cualquier otra excepción (por ejemplo, una llave inválida) detiene la pregunta.
    """
