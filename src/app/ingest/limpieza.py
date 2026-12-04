"""Limpieza del texto que PyMuPDF extrae de los PDFs de diputados.gob.mx."""


def limpiar_pagina(texto: str) -> str:
    """Limpia el texto crudo de UNA página y lo deja listo para unirse con las demás.

    Reglas (cada una tiene su test en tests/test_limpieza.py):

    1. Quita el encabezado: todas las líneas desde el inicio de la página hasta la
       línea "N de M" inclusive (por ejemplo "2 de 40"). Se corta por posición, no
       por contenido: el título del reglamento también puede aparecer en el cuerpo.
       Si la página no tiene línea "N de M", no se quita nada.
    2. Quita los espacios al final de cada línea.
    3. Convierte varias líneas vacías seguidas en una sola.
    4. Quita las líneas vacías al inicio y al final del resultado.

    Pista: `str.splitlines()`, `str.rstrip()` y el módulo `re` para reconocer "N de M".
    """
    raise NotImplementedError
