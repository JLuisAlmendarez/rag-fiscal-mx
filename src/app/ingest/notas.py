"""Notas de reforma: se quitan del texto legal y se conservan sus fechas."""

from datetime import date


def separar_notas(texto: str) -> tuple[str, list[date]]:
    """Quita las notas de reforma de un texto ya limpio y regresa (texto, fechas).

    `texto` viene de `limpiar_pagina` (sin espacios al final de las líneas y con las
    páginas ya unidas). Reglas, cada una con su test en tests/test_notas.py:

    1. Una nota EMPIEZA en una línea que:
       a) comienza con un elemento seguido de un verbo de reforma y "DOF":
          elemento: Artículo, Párrafo (también "Párrafo con fracciones/incisos/numerales"),
                    Fracción, Inciso, Numeral, Apartado, Capítulo, Título, Sección, Tabla,
                    "Denominación del Capítulo/Título/Sección";
          verbo:    reformado, adicionado, derogado o recorrido, en cualquier género y
                    número (reformada, adicionadas, ...).
          Ej.: "Párrafo reformado DOF 12-11-2021", "Fracción adicionada DOF 30-12-2002".
          Ojo: entre palabras puede haber MÁS DE UN espacio (hay un caso real en la LISR).
       b) comienza con "Multa", "Multas", "Cantidad" o "Cantidades" y contiene
          "resolución miscelánea fiscal DOF".
       c) comienza con "Reforma DOF dd-mm-aaaa:".
       d) comienza con "Nota:".
    2. La nota ABARCA desde esa línea hasta antes de la siguiente línea vacía (o hasta
       el final del texto). Así se cubren las notas partidas en varias líneas.
    3. Las FECHAS que se regresan son todas las dd-mm-aaaa de las notas quitadas, como
       `datetime.date`, sin repetir y ordenadas de la más antigua a la más reciente.
       Las fechas de las notas "Nota:" NO se cuentan: son editoriales e históricas.
    4. Después de quitar las notas no deben quedar dos líneas vacías seguidas, ni
       líneas vacías al inicio o al final.
    5. Todo lo demás se conserva tal cual. En particular:
       - "Artículo 2. Derogado." es texto legal, no una nota.
       - La nota de la SCJN ("Párrafo declarado parcialmente inválido…") se queda.

    Pistas: arma una expresión regular para cada tipo de inicio (1a-1d) y recorre las
    líneas con una bandera "estoy dentro de una nota". `datetime.strptime(f, "%d-%m-%Y")`
    convierte una fecha.
    """
    raise NotImplementedError
