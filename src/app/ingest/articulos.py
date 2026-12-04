"""Identificador canónico de artículo: la misma forma para títulos y referencias."""

import re

# Las palabras-sufijo aparecen con distintas mayúsculas y a veces sin acento.
_PALABRAS = {
    "bis": "Bis",
    "ter": "Ter",
    "quater": "Quáter",
    "quáter": "Quáter",
    "quinquies": "Quinquies",
    "quintus": "Quintus",
    "sexies": "Sexies",
    "septies": "Septies",
    "octies": "Octies",
}

_IDENTIFICADOR = re.compile(
    # número, con "o" ordinal opcional: "1", "1o"
    r"^(?P<numero>\d+)o?"
    # letra opcional, separada por guion, punto o espacio: "-A", ".-A", " A".
    # Debe ir sola: la "B" de "Bis" no cuenta como letra.
    r"(?:[\s.\-]*(?P<letra>[A-Z])(?![A-Za-zÁÉÍÓÚáéíóú]))?"
    # palabra opcional, en cualquier combinación de mayúsculas: "Bis", "BIS", "Quater"
    r"(?:[\s.\-]*(?P<palabra>(?i:bis|ter|qu[áa]ter|quinquies|quintus|sexies|septies|octies)))?"
    # puntuación sobrante al final: "1o." o "4o.-A.-"
    r"[\s.\-]*$"
)


def normalizar_articulo(crudo: str) -> str:
    """Convierte cualquier forma de un identificador de artículo a su forma canónica.

    La forma canónica es: número, luego "-LETRA" si la hay, luego " Palabra" si la hay.

        "1o.-A BIS"   -> "1-A Bis"      (LIVA)
        "4o.-A"       -> "4-A"          (CFF)
        "20-Bis"      -> "20 Bis"       (CFF)
        "18-H QUÁTER" -> "18-H Quáter"  (LIVA)
        "1o."         -> "1"

    Se aplica igual al título de cada artículo y a cada referencia: así "artículo
    1o.-A" en el RLIVA encuentra el "Artículo 1o.-A.-" de la LIVA.

    Recibe un identificador ya recortado; decidir qué parte del texto es el
    identificador es trabajo del extractor. Lanza ValueError si no lo reconoce.
    """
    m = _IDENTIFICADOR.match(crudo.strip())
    if m is None:
        raise ValueError(f"identificador de artículo no reconocido: {crudo!r}")
    canonico = m["numero"]
    if m["letra"]:
        canonico += f"-{m['letra']}"
    if m["palabra"]:
        canonico += f" {_PALABRAS[m['palabra'].lower()]}"
    return canonico
