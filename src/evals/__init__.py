"""Evaluación: golden set y corridas de comparación."""

import os

# DeepEval manda telemetría a sus servidores si no se le dice lo contrario. Va aquí para
# que valga antes de cualquier `import deepeval` del paquete, se corra como se corra.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
