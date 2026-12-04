"""Crea `.env` a partir de `.env.example`, llenando los secretos con valores aleatorios.

Uso: `uv run python scripts/init_env.py`  (no sobrescribe un `.env` existente).
"""

import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fill(line: str) -> str:
    if "=" not in line or line.lstrip().startswith("#"):
        return line
    key, value = line.split("=", 1)
    match value.strip():
        case "GENERAR":
            return f"{key}={secrets.token_urlsafe(24)}"
        case "GENERAR_HEX64":
            return f"{key}={secrets.token_hex(32)}"
        case "GENERAR_PK":
            return f"{key}=pk-lf-{secrets.token_hex(16)}"
        case "GENERAR_SK":
            return f"{key}=sk-lf-{secrets.token_hex(16)}"
        case _:
            return line


def expand(lines: list[str]) -> list[str]:
    """Resuelve ${VAR} dentro del mismo archivo (pydantic-settings no lo hace)."""
    values: dict[str, str] = {}
    out: list[str] = []
    for line in lines:
        if "=" not in line or line.lstrip().startswith("#"):
            out.append(line)
            continue
        key, value = line.split("=", 1)
        value = re.sub(r"\$\{(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), value)
        values[key] = value
        out.append(f"{key}={value}")
    return out


def main() -> None:
    target = ROOT / ".env"
    if target.exists():
        sys.exit(".env ya existe; no se sobrescribe.")
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    target.write_text("\n".join(expand([fill(x) for x in lines])) + "\n", encoding="utf-8")
    print("Listo: .env creado. Agrega ANTHROPIC_API_KEY y VOYAGE_API_KEY.")


if __name__ == "__main__":
    main()
