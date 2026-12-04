# pyright: basic
# PyMuPDF casi no trae tipos; este script de exploración no necesita modo strict.
"""Muestra el texto crudo de un PDF tal como lo extrae PyMuPDF.

Uso: uv run python scripts/ver_pdf.py data/reglamentos/RCFF.pdf 1 3
     (archivo, página inicial, página final; las páginas empiezan en 1)
"""

import sys

import pymupdf


def main() -> None:
    ruta, desde, hasta = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with pymupdf.open(ruta) as doc:
        print(f"{ruta}: {doc.page_count} páginas\n")
        for num in range(desde, hasta + 1):
            texto = str(doc[num - 1].get_text())  # get_text() sin argumentos regresa str
            print(f"{'=' * 30} PÁGINA {num} {'=' * 30}")
            # repr por línea: deja ver espacios sobrantes y caracteres invisibles
            for linea in texto.splitlines():
                print(repr(linea))


if __name__ == "__main__":
    main()
