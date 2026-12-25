"""H₀ statistical engine.

PURE PYTHON. This package must never import LLM libraries or any other `backend` layer
(agents, api, db, data_layer, critic, evals). It takes plain data (pandas/numpy objects)
in and returns plain results out, which makes every number it produces deterministic,
unit-testable and reproducible. Enforced by `tests/test_import_boundary.py`.
"""

# Stored with every test result (spec rule 5: reproducibility). Bump on any change
# that could alter a statistic.
ENGINE_VERSION = "0.1.0"
