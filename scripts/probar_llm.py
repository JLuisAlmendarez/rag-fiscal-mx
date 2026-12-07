"""Dos llamadas reales a Claude con el mismo sistema: muestra respuesta, tokens, costo y caché.

Uso: make probar-llm   (o: uv run python scripts/probar_llm.py)
Gasta menos de un centavo con Haiku.

La primera llamada debería ESCRIBIR la caché (cache_escritura > 0) y la segunda LEERLA
(cache_lectura > 0). Si las dos salen en 0, el prefijo no llegó a los 512 tokens mínimos.
"""

import asyncio

from app.llm import Mensaje, Respuesta, crear_llm, es_prompt_largo

# Un sistema de ~1,000 tokens, por encima del mínimo de 512 para que entre en caché.
SISTEMA = (
    "Eres un asistente que explica el derecho fiscal federal mexicano (CFF, LISR y LIVA, "
    "con sus reglamentos) a una persona física, en español y en un párrafo breve. "
) + "Cita siempre el artículo en que te basas. " * 120


def mostrar(n: int, r: Respuesta) -> None:
    u = r.uso
    print(f"--- llamada {n} ({r.modelo}) ---")
    print(r.texto.strip()[:300])
    print(
        f"tokens: entrada={u.entrada} cache_escritura={u.cache_escritura} "
        f"cache_lectura={u.cache_lectura} salida={u.salida}"
    )
    largo = " (tarifa de prompt largo)" if es_prompt_largo(r.modelo, u) else ""
    print(f"costo: {r.costo_usd:.6f} USD{largo}\n")


async def main() -> None:
    llm = crear_llm()
    pregunta = [Mensaje.usuario("¿Cuál es la tasa general del IVA?")]
    primera = await llm.chat(sistema=SISTEMA, mensajes=pregunta, max_tokens=2000)
    mostrar(1, primera)
    segunda = await llm.chat(sistema=SISTEMA, mensajes=pregunta, max_tokens=2000)
    mostrar(2, segunda)
    total = primera.costo_usd + segunda.costo_usd
    cache = "sí" if segunda.uso.cache_lectura > 0 else "NO"
    print(f"total: {total:.6f} USD · la segunda leyó de caché: {cache}")


if __name__ == "__main__":
    asyncio.run(main())
