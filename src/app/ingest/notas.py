"""Notas de reforma: se quitan del texto legal y se conservan sus fechas."""

import re
from datetime import date, datetime

_FECHA = re.compile(r"\d{2}-\d{2}-\d{4}")

# Regla 1a: elemento + verbo de reforma + DOF. \s+ acepta uno o más espacios.
_ELEMENTO = (
    r"(?:Artículo|Párrafo(?:\s+con\s+(?:fracciones|incisos|numerales))?|Fracción|Inciso|"
    r"Numeral|Apartado|Capítulo|Título|Sección|Tabla|"
    r"Denominación\s+del\s+(?:Capítulo|Título|Sección))"
)
_VERBO = r"(?:reformad|adicionad|derogad|recorrid)[oa]s?"

_INICIOS_DE_REFORMA = [
    re.compile(rf"^{_ELEMENTO}\s+{_VERBO}\s+DOF\b"),  # 1a
    re.compile(r"^(?:Multas?|Cantidad(?:es)?)\b.*resolución miscelánea fiscal DOF"),  # 1b
    re.compile(r"^Reforma DOF \d{2}-\d{2}-\d{4}:"),  # 1c
]
_NOTA_EDITORIAL = re.compile(r"^Nota:")  # 1d


def separar_notas(texto: str) -> tuple[str, list[date]]:
    """Quita las notas de reforma de un texto ya limpio y regresa (texto, fechas).

    Reglas (cada una con su test en tests/test_notas.py):

    1. Una nota empieza en una línea que coincide con 1a, 1b, 1c o 1d (arriba).
    2. La nota abarca desde esa línea hasta antes de la siguiente línea vacía.
    3. Se regresan las fechas dd-mm-aaaa de las notas quitadas, sin repetir y
       ordenadas. Las de "Nota:" no cuentan: son editoriales e históricas.
    4. No quedan dos líneas vacías seguidas, ni vacías al inicio o al final.
    5. Todo lo demás se conserva: "Artículo 2. Derogado." y la nota de la SCJN.
    """
    resultado: list[str] = []
    fechas: set[date] = set()
    dentro_de_nota = False
    es_editorial = False

    for linea in texto.split("\n"):
        # Regla 2: una línea vacía cierra cualquier nota abierta.
        if linea == "":
            dentro_de_nota = False
        # Regla 1: ¿empieza una nota aquí?
        elif not dentro_de_nota:
            if any(p.match(linea) for p in _INICIOS_DE_REFORMA):
                dentro_de_nota, es_editorial = True, False
            elif _NOTA_EDITORIAL.match(linea):
                dentro_de_nota, es_editorial = True, True

        if dentro_de_nota:
            # Regla 3: guardar fechas, salvo de notas editoriales.
            if not es_editorial:
                for f in _FECHA.findall(linea):
                    fechas.add(datetime.strptime(f, "%d-%m-%Y").date())
            continue  # la línea de nota no pasa al resultado

        # Regla 4: no agregar vacías al inicio ni dos seguidas.
        if linea == "" and (not resultado or resultado[-1] == ""):
            continue
        resultado.append(linea)

    # Regla 4: sin vacías al final.
    while resultado and resultado[-1] == "":
        resultado.pop()

    return "\n".join(resultado), sorted(fechas)
