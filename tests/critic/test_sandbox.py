from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.critic.sandbox import _ENV_PASSTHROUGH, check_code_safety, run_in_sandbox
from backend.critic.sandbox_runner import scramble_future
from tests.critic.strategies import CLEAN_MOMENTUM

HEADER = "import pandas as pd\nimport numpy as np\n"


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2022-01-03", periods=300)
    return pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.01, (300, 8)), axis=0),
        index=idx,
        columns=[f"S{i}" for i in range(8)],
    )


def _run(code: str, prices: pd.DataFrame, **kw):
    ops = [{"op": "signals", "id": "base", "dataset": "p"}]
    return run_in_sandbox(code, {"p": prices}, ops, **kw)


# ---------------------------------------------------------------- static safety check


@pytest.mark.parametrize(
    ("snippet", "message"),
    [
        ("import os", "import of 'os'"),
        ("import subprocess", "import of 'subprocess'"),
        ("from socket import socket", "import from 'socket'"),
        ("import requests", "import of 'requests'"),
        ("x = eval('1+1')", "use of 'eval'"),
        ("exec('import os')", "use of 'exec'"),
        ("f = open('/etc/passwd')", "use of 'open'"),
        ("m = __import__('os')", "use of '__import__'"),
        ("g = getattr(pd, 'read_csv')", "use of 'getattr'"),
        ("c = ().__class__.__bases__[0].__subclasses__()", "access to '__class__'"),
        ("b = pd.__builtins__", "access to '__builtins__'"),
    ],
)
def test_dangerous_code_is_rejected_before_running(snippet: str, message: str) -> None:
    code = HEADER + snippet + "\ndef generate_signals(prices):\n    return prices\n"
    problems = check_code_safety(code)
    assert any(message in p for p in problems), problems


def test_safe_code_passes_and_entry_point_is_required() -> None:
    assert check_code_safety(CLEAN_MOMENTUM) == []
    assert any("generate_signals" in p for p in check_code_safety("x = 1"))
    assert any("syntax error" in p for p in check_code_safety("def broken(:"))


def test_rejected_code_never_starts_a_process(prices: pd.DataFrame) -> None:
    res = _run("import os\ndef generate_signals(prices):\n    return prices\n", prices)
    assert not res.ok
    assert "safety check" in (res.error or "")
    assert res.seconds == 0.0


def test_secrets_are_not_passed_to_the_child_environment() -> None:
    for name in ("DATABASE_URL", "API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
        assert name not in _ENV_PASSTHROUGH


# ---------------------------------------------------------------- execution


def test_clean_strategy_runs_and_returns_weights(prices: pd.DataFrame) -> None:
    res = _run(CLEAN_MOMENTUM, prices)
    assert res.ok, res.error
    assert res.op_ok("base")
    out = res.frames["base"]
    assert out.shape == prices.shape
    assert list(out.columns) == list(prices.columns)
    assert set(np.unique(out.to_numpy())) <= {0.0, 1.0}


def test_runtime_error_in_user_code_is_reported_not_raised(prices: pd.DataFrame) -> None:
    code = HEADER + "def generate_signals(prices):\n    return prices['NOPE']\n"
    res = _run(code, prices)
    assert res.ok  # the sandbox itself worked
    assert not res.op_ok("base")
    assert "KeyError" in (res.op_error("base") or "")


def test_wrong_return_type_is_reported(prices: pd.DataFrame) -> None:
    res = _run(HEADER + "def generate_signals(prices):\n    return 42\n", prices)
    assert "must return a pandas DataFrame" in (res.op_error("base") or "")


def test_network_access_is_blocked_at_runtime(prices: pd.DataFrame) -> None:
    # Passes the static check (only pandas is imported) but tries to reach the network.
    code = HEADER + (
        "def generate_signals(prices):\n"
        "    pd.read_csv('http://example.com/data.csv')\n"
        "    return prices\n"
    )
    res = _run(code, prices)
    assert not res.op_ok("base")
    assert "not allowed" in (res.op_error("base") or "")


def test_file_writes_are_blocked_at_runtime(prices: pd.DataFrame) -> None:
    code = HEADER + (
        "def generate_signals(prices):\n    prices.to_csv('stolen.csv')\n    return prices\n"
    )
    res = _run(code, prices)
    assert not res.op_ok("base")
    assert "writing files is not allowed" in (res.op_error("base") or "")


def test_disallowed_import_inside_a_function_is_blocked_at_runtime(prices: pd.DataFrame) -> None:
    # importlib is in no whitelist; even if it slipped past the static check, the guarded
    # __import__ in the child refuses it. Here we check the static layer catches it first.
    code = HEADER + "def generate_signals(prices):\n    import importlib\n    return prices\n"
    assert any("importlib" in p for p in check_code_safety(code))


def test_infinite_loop_is_killed_by_the_timeout(prices: pd.DataFrame) -> None:
    code = HEADER + "def generate_signals(prices):\n    while True:\n        pass\n"
    res = _run(code, prices, timeout_s=4)
    assert not res.ok
    assert res.timed_out
    assert "time limit" in (res.error or "")
    # Regression: on Windows the venv python.exe is a launcher; killing only the launcher
    # left the real interpreter spinning forever. No runner process may survive.
    assert _runner_processes() == []


def _runner_processes() -> list[int]:
    import time

    import psutil

    time.sleep(0.5)  # give the OS a moment to reap killed processes
    pids = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if any("sandbox_runner.py" in part for part in (p.info["cmdline"] or [])):
                pids.append(p.info["pid"])
        except psutil.Error:
            continue
    return pids


def test_memory_hog_is_stopped(prices: pd.DataFrame) -> None:
    code = HEADER + (
        "def generate_signals(prices):\n"
        "    blocks = [np.ones((4000, 4000)) for _ in range(40)]   # ~5 GB\n"
        "    return prices\n"
    )
    res = _run(code, prices, memory_mb=400, timeout_s=60)
    # Either the watchdog/rlimit killed the process, or NumPy raised MemoryError inside it.
    assert res.memory_exceeded or not res.op_ok("base")
    assert _runner_processes() == []


# ---------------------------------------------------------------- ops


def test_truncated_and_scrambled_ops_return_one_row_per_position(prices: pd.DataFrame) -> None:
    ops = [
        {"op": "signals", "id": "base", "dataset": "p"},
        {"op": "truncated", "id": "trunc", "dataset": "p", "positions": [200, 250]},
        {"op": "scrambled", "id": "scr", "dataset": "p", "positions": [200, 250], "seed": 1},
        {
            "op": "grid",
            "id": "grid",
            "dataset": "p",
            "combos": [{"lookback": 63}, {"lookback": 126}],
        },
    ]
    res = run_in_sandbox(CLEAN_MOMENTUM, {"p": prices}, ops)
    assert res.ok, res.error
    assert all(res.op_ok(o["id"]) for o in ops)
    dates = prices.index[[200, 250]]
    for key in ("trunc", "scr"):
        assert list(res.frames[key].index) == list(dates)
        # A clean strategy gives the same answer whatever happens after the decision date.
        pd.testing.assert_frame_equal(
            res.frames[key], res.frames["base"].loc[dates], check_freq=False
        )
    assert {"grid_0", "grid_1"} <= set(res.frames)


def test_scramble_keeps_the_past_and_changes_the_future(prices: pd.DataFrame) -> None:
    out = scramble_future(prices, 100, np.random.default_rng(0))
    pd.testing.assert_frame_equal(out.iloc[:101], prices.iloc[:101])
    assert not np.allclose(out.iloc[101:].to_numpy(), prices.iloc[101:].to_numpy())
    # Same set of daily returns, in a different order: realistic but uninformative.
    orig = np.sort(prices.pct_change().iloc[101:].to_numpy(), axis=0)
    scr = np.sort(out.pct_change().iloc[101:].to_numpy(), axis=0)
    assert np.allclose(orig, scr)


def test_scikit_learn_strategies_run_in_the_sandbox(prices: pd.DataFrame) -> None:
    """Regression: importing scikit-learn sets environment variables, which the audit hook
    used to block, so every ML strategy failed with a PermissionError."""
    code = (
        "import pandas as pd\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.linear_model import Ridge\n"
        "def generate_signals(prices):\n"
        "    feat = prices.pct_change(5).shift(1).fillna(0.0)\n"
        "    train = feat.iloc[:150]\n"
        "    scaler = StandardScaler().fit(train)\n"
        "    model = Ridge().fit(scaler.transform(train), train.mean(axis=1))\n"
        "    scaled = pd.DataFrame(scaler.transform(feat), index=feat.index, columns=feat.columns)\n"
        "    return scaled.rank(axis=1, pct=True)\n"
    )
    res = _run(code, prices)
    assert res.ok, res.error
    assert res.op_ok("base"), res.op_error("base")
    assert res.frames["base"].shape == prices.shape
