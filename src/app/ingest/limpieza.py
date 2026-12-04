"""Limpieza del texto que PyMuPDF extrae de los PDFs de diputados.gob.mx."""

import re

_PAGINA = re.compile(r"^\d+ de \d+$")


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
    """
    # Regla 2: partir en líneas y quitar espacios al final de cada una.
    lineas = [linea.rstrip() for linea in texto.splitlines()]

    # Regla 1: cortar todo hasta la primera línea "N de M", inclusive.
    for i, linea in enumerate(lineas):
        if _PAGINA.match(linea):
            lineas = lineas[i + 1 :]
            break

    # Reglas 3 y 4 (inicio): no agregar una vacía al principio ni después de otra vacía.
    resultado: list[str] = []
    for linea in lineas:
        if linea == "" and (not resultado or resultado[-1] == ""):
            continue
        resultado.append(linea)

    # Regla 4 (final): quitar las vacías del final.
    while resultado and resultado[-1] == "":
        resultado.pop()

    return "\n".join(resultado)
