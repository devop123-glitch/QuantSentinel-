"""Architecture test: `backend/engine/` must stay a pure, deterministic statistics library.

Why this matters: spec rule 2 says no LLM-produced number may reach the user. If the engine
can never import an LLM library (or any layer that does), the guarantee is structural rather
than a matter of discipline. Keeping it free of I/O layers (db, api, data_layer) also makes
every engine function unit-testable on synthetic data.

Two complementary checks:
1. Static: parse every engine file with `ast` and inspect its import statements, resolving
   relative imports. Catches violations even in code paths that never run during tests.
2. Runtime: import every engine module in a fresh interpreter and inspect `sys.modules`.
   Catches transitive imports the static scan cannot see.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "backend" / "engine"

# Top-level packages of LLM / agent / embedding libraries. Any module whose name equals one of
# these or starts with "<name>." is forbidden. Entries ending in "_" are prefixes
# (e.g. "langchain_" covers langchain_core, langchain_ollama, langchain_groq, ...).
FORBIDDEN_EXTERNAL = (
    "langchain",
    "langchain_",
    "langgraph",
    "langsmith",
    "ollama",
    "groq",
    "openai",
    "anthropic",
    "google.generativeai",
    "google.genai",
    "litellm",
    "sentence_transformers",
    "transformers",
    "tiktoken",
)

# Inside our own code base, the engine may import only itself.
ALLOWED_INTERNAL_PREFIX = "backend.engine"


def _is_forbidden(module: str) -> bool:
    # The root `backend` package is always loaded as the parent of backend.engine and holds
    # only __version__; what matters is which *sub*packages get imported.
    if module.startswith("backend."):
        return not (
            module == ALLOWED_INTERNAL_PREFIX or module.startswith(ALLOWED_INTERNAL_PREFIX + ".")
        )
    for name in FORBIDDEN_EXTERNAL:
        if name.endswith("_"):
            if module.startswith(name):
                return True
        elif module == name or module.startswith(name + "."):
            return True
    return False


def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_relative(module: str | None, level: int, current_module: str, is_pkg: bool) -> str:
    """Resolve `from <level dots><module> import ...` to an absolute module name."""
    package_parts = current_module.split(".") if is_pkg else current_module.split(".")[:-1]
    base = package_parts[: len(package_parts) - (level - 1)] if level > 1 else package_parts
    return ".".join([*base, module] if module else base)


def find_violations(source: str, current_module: str, is_pkg: bool = False) -> list[str]:
    """Return a description of every forbidden import in `source`."""
    violations: list[str] = []
    for node in ast.walk(ast.parse(source)):
        imported: list[str] = []
        if isinstance(node, ast.Import):
            imported = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = (
                _resolve_relative(node.module, node.level, current_module, is_pkg)
                if node.level
                else (node.module or "")
            )
            imported = [base]
            # `from backend import agents` / `from google import genai` import a submodule.
            imported += [f"{base}.{alias.name}" for alias in node.names if alias.name != "*"]
        elif isinstance(node, ast.Call):
            # Dynamic imports would bypass the static scan, so the engine may not use them.
            func = node.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else ""
            )
            if name in {"import_module", "__import__"}:
                violations.append(f"line {node.lineno}: dynamic import via {name}()")
            continue
        else:
            continue
        violations.extend(
            f"line {node.lineno}: imports {mod}" for mod in imported if _is_forbidden(mod)
        )
    return violations


def _engine_files() -> list[Path]:
    files = sorted(ENGINE_DIR.rglob("*.py"))
    assert files, f"no Python files found under {ENGINE_DIR}"
    return files


# ---------------------------------------------------------------- the real checks


@pytest.mark.parametrize(
    "path", _engine_files(), ids=lambda p: str(p.relative_to(REPO_ROOT).as_posix())
)
def test_engine_file_has_no_forbidden_imports(path: Path) -> None:
    violations = find_violations(
        path.read_text(encoding="utf-8"),
        current_module=_module_name(path, REPO_ROOT),
        is_pkg=path.name == "__init__.py",
    )
    assert not violations, f"{path.relative_to(REPO_ROOT)} breaks the engine boundary:\n" + (
        "\n".join(violations)
    )


def test_importing_engine_loads_no_forbidden_modules() -> None:
    modules = [_module_name(p, REPO_ROOT) for p in _engine_files()]
    script = textwrap.dedent(
        f"""
        import importlib, json, sys
        for m in {modules!r}:
            importlib.import_module(m)
        print(json.dumps(sorted(sys.modules)))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = result.stdout.strip().splitlines()[-1]
    leaked = [m for m in json.loads(loaded) if _is_forbidden(m)]
    assert not leaked, f"importing the engine pulled in forbidden modules: {leaked}"


# ---------------------------------------------------------------- tests of the checker itself
# Without these, a bug in find_violations could make the boundary test pass vacuously.


@pytest.mark.parametrize(
    "source",
    [
        "import langchain",
        "import langchain_core.messages",
        "from langchain_ollama import ChatOllama",
        "from langgraph.graph import StateGraph",
        "import openai as oa",
        "from google import genai",
        "import google.generativeai",
        "import sentence_transformers",
        "from backend.agents import grounding",
        "from backend import agents",
        "import backend.db.models",
        "from backend.core.config import get_settings",
        "from ..agents import llm_provider",
        "from .. import data_layer",
        "import importlib\nimportlib.import_module('openai')",
        "__import__('langchain')",
    ],
)
def test_checker_flags_violation(source: str) -> None:
    assert find_violations(source, current_module="backend.engine.stats_tests")


@pytest.mark.parametrize(
    "source",
    [
        "import numpy as np",
        "import pandas as pd",
        "from scipy import stats",
        "import statsmodels.api as sm",
        "from backend.engine import ENGINE_VERSION",
        "from backend.engine.costs import total_cost",
        "from . import signals",
        "from .signals import momentum",
        "from google.protobuf import message",  # google.* is fine unless it is an LLM SDK
        "import langchainish_but_not_really",  # name merely starts with 'langchain'
    ],
)
def test_checker_allows_clean_import(source: str) -> None:
    assert not find_violations(source, current_module="backend.engine.stats_tests")


def test_relative_import_resolution_from_package_init() -> None:
    # In backend/engine/__init__.py, `from .. import agents` refers to backend.agents.
    assert find_violations("from .. import agents", current_module="backend.engine", is_pkg=True)
    assert not find_violations(
        "from . import signals", current_module="backend.engine", is_pkg=True
    )
