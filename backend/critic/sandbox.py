"""Safe execution of user strategy code.

The strategy interface (documented to users):

    import pandas as pd

    PARAM_GRID = {"lookback": [63, 126, 252]}        # optional: variants you tried

    def generate_signals(prices: pd.DataFrame, lookback: int = 126) -> pd.DataFrame:
        '''prices: (date x symbol) adjusted closes.
        Return a (date x symbol) frame of target weights; row t = the portfolio you want
        to hold, decided with the information available at the close of t.
        Positive = long, negative = short. Scale does not matter (rows are normalised).'''

Defence in depth
1. **Static pre-check** (`check_code_safety`): import whitelist, no eval/exec/open/getattr,
   no dunder attribute access (the usual sandbox-escape route). Rejected code never runs.
2. **Separate process** with a stripped environment (no API keys, no DATABASE_URL), isolated
   mode (`python -I`), its own temp directory, restricted builtins and import hook.
3. **Audit hook** in the child denying network, subprocess and file-write operations.
4. **Resource limits**: wall-clock timeout; memory cap (rlimit on Linux, RSS watchdog on
   Windows).
5. Results come back as Parquet/JSON only — nothing from the child is unpickled.

This is a robust tripwire for a research tool, not a hardened multi-tenant jail: native
extensions could in principle bypass audit hooks. The deployment adds the real boundary
(container, non-root user, no credentials in the container's sandbox environment).
"""

from __future__ import annotations

import ast
import contextlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from backend.critic.sandbox_runner import ALLOWED_IMPORTS, BLOCKED_BUILTINS

log = logging.getLogger(__name__)
RUNNER = Path(__file__).with_name("sandbox_runner.py")
_ENV_PASSTHROUGH = ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "LD_LIBRARY_PATH", "LANG")
FORBIDDEN_NAMES = set(BLOCKED_BUILTINS) | {"__import__", "__builtins__"}


def check_code_safety(source: str) -> list[str]:
    """Static pre-check. Returns a list of violations (empty = safe to run in the sandbox)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error on line {exc.lineno}: {exc.msg}"]
    problems: list[str] = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"line {line}: import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"line {line}: import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"line {line}: use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"line {line}: access to '{node.attr}' is not allowed")
    has_entry = any(
        isinstance(n, ast.FunctionDef) and n.name == "generate_signals" for n in tree.body
    )
    if not has_entry:
        problems.append("the code must define a top-level function `generate_signals(prices)`")
    return sorted(set(problems))


@dataclass
class SandboxResult:
    ok: bool
    error: str | None = None
    ops: dict[str, dict[str, Any]] = field(default_factory=dict)
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    seconds: float = 0.0
    timed_out: bool = False
    memory_exceeded: bool = False

    def op_ok(self, op_id: str) -> bool:
        return bool(self.ops.get(op_id, {}).get("ok"))

    def op_error(self, op_id: str) -> str | None:
        return self.ops.get(op_id, {}).get("error") or self.error


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill the child *and everything it started*.

    On Windows the ``python.exe`` of a virtual environment is a small launcher that starts
    the real interpreter as a child process. Killing only the launcher would leave the user's
    code running (and an infinite loop burning CPU forever), so we always kill the tree.
    """
    try:
        import psutil

        try:
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                with contextlib.suppress(psutil.Error):
                    child.kill()
        except psutil.Error:
            pass
    except ImportError:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False
            )
    with contextlib.suppress(OSError):
        proc.kill()


def _tree_rss(proc: subprocess.Popen[bytes]) -> int:
    """Resident memory of the child and all its descendants, in bytes."""
    import psutil

    total = 0
    try:
        parent = psutil.Process(proc.pid)
        for p in [parent, *parent.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                continue
    except psutil.Error:
        pass
    return total


def _watch_memory(proc: subprocess.Popen[bytes], limit_mb: int, flag: dict[str, bool]) -> None:
    """Kill the child tree if its resident memory exceeds the limit.

    The rlimit set inside the child covers Linux; this watchdog covers Windows (which has no
    rlimit) and measures the whole process tree for the launcher reason given above.
    """
    try:
        import psutil  # noqa: F401
    except ImportError:
        return
    while proc.poll() is None:
        if _tree_rss(proc) > limit_mb * 1024 * 1024:
            flag["exceeded"] = True
            _kill_tree(proc)
            return
        time.sleep(0.1)


def run_in_sandbox(
    code: str,
    datasets: dict[str, pd.DataFrame],
    ops: list[dict[str, Any]],
    *,
    timeout_s: float = 120.0,
    memory_mb: int = 1536,
) -> SandboxResult:
    """Run ``ops`` against user ``code`` in a locked-down child process."""
    problems = check_code_safety(code)
    if problems:
        return SandboxResult(
            ok=False, error="code rejected by safety check: " + "; ".join(problems)
        )

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="h0-sandbox-") as tmp:
        root = Path(tmp)
        (root / "strategy.py").write_text(code, encoding="utf-8")
        for name, frame in datasets.items():
            frame.to_parquet(root / f"data_{name}.parquet")
        (root / "job.json").write_text(
            json.dumps({"datasets": list(datasets), "ops": ops, "memory_mb": memory_mb}),
            encoding="utf-8",
        )
        env = {k: os.environ[k] for k in _ENV_PASSTHROUGH if k in os.environ}
        env |= {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        proc = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", str(RUNNER), str(root)],
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        mem_flag = {"exceeded": False}
        watchdog = threading.Thread(
            target=_watch_memory, args=(proc, memory_mb, mem_flag), daemon=True
        )
        watchdog.start()
        timed_out = False
        try:
            _, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            _, stderr = proc.communicate()
            timed_out = True
        elapsed = time.perf_counter() - started

        if timed_out:
            return SandboxResult(
                False,
                f"strategy exceeded the {timeout_s:.0f}s time limit",
                seconds=elapsed,
                timed_out=True,
            )
        if mem_flag["exceeded"]:
            return SandboxResult(
                False,
                f"strategy exceeded the {memory_mb} MB memory limit",
                seconds=elapsed,
                memory_exceeded=True,
            )
        result_path = root / "out" / "result.json"
        if not result_path.exists():
            tail = stderr.decode("utf-8", "replace")[-600:]
            return SandboxResult(
                False, f"sandbox process failed (exit {proc.returncode}): {tail}", seconds=elapsed
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        frames = {p.stem: pd.read_parquet(p) for p in sorted((root / "out").glob("*.parquet"))}
    return SandboxResult(
        ok=bool(payload.get("ok")),
        error=payload.get("error"),
        ops=payload.get("ops", {}),
        frames=frames,
        seconds=elapsed,
    )
