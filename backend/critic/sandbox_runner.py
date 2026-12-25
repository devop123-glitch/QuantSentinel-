"""Child-process entry point of the sandbox. Run as a script: ``python -I sandbox_runner.py DIR``.

It deliberately imports nothing from the H₀ code base (so user code cannot reach our settings,
database or LLM clients) and exchanges data with the parent only through files in ``DIR``:

    in:   job.json, strategy.py, data_<name>.parquet
    out:  result.json, <op id>.parquet

Outputs are Parquet/JSON, never pickle: the parent must not unpickle data produced by
untrusted code.
"""

from __future__ import annotations

import builtins
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ALLOWED_IMPORTS = {
    "pandas",
    "numpy",
    "math",
    "statistics",
    "itertools",
    "functools",
    "collections",
    "dataclasses",
    "typing",
    "datetime",
    "scipy",
    "sklearn",
    "statsmodels",
    "__future__",
    "operator",
    "warnings",
    "random",
    "decimal",
    "fractions",
    "bisect",
    "heapq",
    "enum",
    "abc",
    "re",
    "numbers",
    "copy",
}
BLOCKED_BUILTINS = (
    "open",
    "eval",
    "exec",
    "compile",
    "input",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
# Note: os.putenv / os.unsetenv are deliberately NOT blocked. scikit-learn and its
# dependencies set thread-count variables when imported, and changing this process's own
# environment is harmless once it can no longer start other processes or reach the network.
_BLOCKED_EVENTS = (
    "socket.",
    "subprocess.",
    "os.system",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "os.fork",
    "os.startfile",
    "os.kill",
    "webbrowser.",
    "ftplib.",
    "smtplib.",
    "urllib.",
    "http.client.",
    "winreg.",
    "shutil.",
    "os.remove",
    "os.rename",
    "os.rmdir",
    "os.mkdir",
    "os.chmod",
    "os.chown",
    "os.link",
    "os.symlink",
    "os.truncate",
)


def install_audit_hook(out_dir: Path) -> None:
    """Deny network, process and file-write access for the rest of this process.

    Audit hooks cannot be removed once added. They are a strong tripwire, not a complete
    security boundary (native code can bypass them); in production the API also runs inside a
    container as a non-root user.
    """
    allowed = str(out_dir.resolve())

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open":
            path, mode, flags = [*args, None, None, None][:3]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & _WRITE_FLAGS
            )
            if writing and not str(Path(str(path)).resolve()).startswith(allowed):
                raise PermissionError(f"sandbox: writing files is not allowed ({path})")
            return
        if event.startswith(_BLOCKED_EVENTS):
            raise PermissionError(f"sandbox: operation not allowed ({event})")

    sys.addaudithook(hook)


def restricted_builtins() -> dict[str, Any]:
    real_import = builtins.__import__

    def guarded_import(
        name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0
    ) -> Any:
        if level == 0 and name.split(".")[0] not in ALLOWED_IMPORTS:
            raise ImportError(f"sandbox: import of '{name}' is not allowed")
        return real_import(name, globals, locals, fromlist, level)

    safe = {k: v for k, v in vars(builtins).items() if k not in BLOCKED_BUILTINS}
    safe["__import__"] = guarded_import
    return safe


def set_memory_limit(memory_mb: int) -> None:
    try:
        import resource  # POSIX only; on Windows the parent enforces the limit

        limit = memory_mb * 1024 * 1024
        resource.setrlimit(  # type: ignore[attr-defined,unused-ignore]
            resource.RLIMIT_AS,  # type: ignore[attr-defined,unused-ignore]
            (limit, limit),
        )
    except (ImportError, ValueError, OSError):
        pass


def scramble_future(prices: pd.DataFrame, pos: int, rng: np.random.Generator) -> pd.DataFrame:
    """Keep rows 0..pos; replace later rows with prices rebuilt from *time-shuffled* returns.

    The future still has realistic volatility and cross-correlation (whole rows of returns
    are permuted together), but which return happens on which day is random. A strategy whose
    output at ``pos`` changes when the future is scrambled is reading the future.
    """
    if pos >= len(prices) - 2:
        return prices
    future_ret = prices.pct_change(fill_method=None).iloc[pos + 1 :].to_numpy()
    shuffled = future_ret[rng.permutation(len(future_ret))]
    growth = np.cumprod(1.0 + np.nan_to_num(shuffled, nan=0.0), axis=0)
    out = prices.copy()
    last = prices.iloc[pos].to_numpy()
    out.iloc[pos + 1 :] = last * growth
    # Columns with no price yet at ``pos`` keep their original (NaN-led) future.
    missing = np.isnan(last)
    if missing.any():
        out.iloc[pos + 1 :, missing] = prices.iloc[pos + 1 :, missing].to_numpy()
    return out


def call_strategy(fn: Any, prices: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = fn(prices.copy(), **params)
    if not isinstance(out, pd.DataFrame):
        raise TypeError(
            f"generate_signals must return a pandas DataFrame, got {type(out).__name__}"
        )
    out = out.reindex(columns=prices.columns)
    out = out[out.index.isin(prices.index)]
    return out.astype(float)


def run_op(fn: Any, op: dict[str, Any], data: dict[str, pd.DataFrame], out_dir: Path) -> None:
    prices = data[op["dataset"]]
    kind, op_id = op["op"], op["id"]
    params = op.get("params") or {}
    if kind == "signals":
        call_strategy(fn, prices, params).to_parquet(out_dir / f"{op_id}.parquet")
    elif kind in {"truncated", "scrambled"}:
        rng = np.random.default_rng(op.get("seed", 0))
        rows = []
        for pos in op["positions"]:
            view = (
                prices.iloc[: pos + 1] if kind == "truncated" else scramble_future(prices, pos, rng)
            )
            out = call_strategy(fn, view, params)
            date = prices.index[pos]
            row = out.loc[date] if date in out.index else pd.Series(np.nan, index=prices.columns)
            rows.append(row.rename(date))
        pd.DataFrame(rows).to_parquet(out_dir / f"{op_id}.parquet")
    elif kind == "grid":
        for i, combo in enumerate(op["combos"]):
            call_strategy(fn, prices, combo).to_parquet(out_dir / f"{op_id}_{i}.parquet")
    else:
        raise ValueError(f"unknown sandbox op {kind}")


def main(job_dir: str) -> int:
    root = Path(job_dir)
    job = json.loads((root / "job.json").read_text(encoding="utf-8"))
    out_dir = root / "out"
    out_dir.mkdir(exist_ok=True)
    result: dict[str, Any] = {"ok": False, "error": None, "ops": {}}
    try:
        data = {name: pd.read_parquet(root / f"data_{name}.parquet") for name in job["datasets"]}
        source = (root / "strategy.py").read_text(encoding="utf-8")
        code = compile(source, "strategy.py", "exec")
        set_memory_limit(int(job.get("memory_mb", 1536)))
        # From here on: no network, no processes, no writes outside out_dir.
        install_audit_hook(out_dir)
        namespace: dict[str, Any] = {"__builtins__": restricted_builtins(), "__name__": "strategy"}
        exec(code, namespace)
        fn = namespace.get("generate_signals")
        if not callable(fn):
            raise AttributeError(
                "strategy must define `generate_signals(prices: pd.DataFrame) -> pd.DataFrame`"
            )
        for op in job["ops"]:
            started = time.perf_counter()
            try:
                run_op(fn, op, data, out_dir)
                result["ops"][op["id"]] = {"ok": True}
            except Exception as exc:
                result["ops"][op["id"]] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=6)[-1500:],
                }
            result["ops"][op["id"]]["seconds"] = round(time.perf_counter() - started, 3)
        result["ok"] = True
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)[-1500:]
    (out_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
