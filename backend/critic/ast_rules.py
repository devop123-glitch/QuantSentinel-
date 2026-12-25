"""Static analysis of strategy code (no execution): parse to an AST and look for the patterns
that most often produce backtests that are too good to be true.

Each rule returns `StaticFinding`s with a line number and evidence. Static findings are
*suspicions with a location*; where possible the dynamic canaries (canaries.py) then measure
whether the suspected bug actually changes the strategy's behaviour.

Rules (rule name: what it catches -> finding type)
  negative_shift:      `.shift(-n)` reads future rows -> lookahead
  centered_rolling:    `.rolling(..., center=True)` includes future rows -> lookahead
  backward_fill:       `.bfill()` / `fillna(method="bfill")` fills from the future -> lookahead
  same_bar_execution:  positions times same-day returns with no lag -> lookahead
  fit_before_split:    scaler/model `.fit()` on non-training data -> data_leakage
  current_universe:    today's constituent list or hard-coded tickers -> survivorship
  parameter_grid:      number of parameter combinations tried -> overfitting
  unadjusted_prices:   raw "Close" where adjusted prices exist -> unadjusted_prices
  missing_costs:       P&L computed with no cost or slippage term -> missing_costs
"""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from typing import Any

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}

_SIGNAL_NAME = re.compile(r"signal|position|weight|holding|\bpos\b|alloc", re.I)
_RETURN_NAME = re.compile(r"ret|pnl|profit", re.I)
_COST_WORD = re.compile(r"cost|commission|fee|slippage|brokerage|\bstt\b|turnover|tcost", re.I)
_TRAIN_NAME = re.compile(r"train|fit_|_fit|in_sample|insample|\bis_", re.I)
_UNIVERSE_NAME = re.compile(r"universe|tickers|symbols|stocks|constituents|members|names", re.I)
_CURRENT_LIST = re.compile(
    r"nifty\s*_?50.*list|ind_nifty|constituent|current_members|nifty50_equity_list|"
    r"sp500.*(list|tickers)|index_members",
    re.I,
)
_TICKER = re.compile(r"^[A-Z][A-Z0-9&\-]{1,14}(\.NS|\.BO)?$")
GRID_WARN_THRESHOLD = 20


@dataclass
class StaticFinding:
    rule: str
    finding_type: str
    severity: str
    line_no: int | None
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _const(node: ast.AST | None) -> Any:
    """Value of a numeric/str/bool constant (handles unary minus), else None."""
    if isinstance(node, ast.Constant):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int | float)
    ):
        return -node.operand.value
    return None


def _call_name(node: ast.Call) -> str:
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


def _kw(node: ast.Call, name: str) -> ast.AST | None:
    return next((k.value for k in node.keywords if k.arg == name), None)


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _src(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


class _Analyzer:
    def __init__(self, tree: ast.Module, source: str):
        self.tree = tree
        self.source = source
        self.findings: list[StaticFinding] = []
        # name -> most recent assigned expression (flow-insensitive, good enough for linting)
        self.assign: dict[str, ast.AST] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.assign[target.id] = node.value
            elif (
                isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value
            ):
                self.assign[node.target.id] = node.value

    def add(
        self,
        rule: str,
        ftype: str,
        severity: str,
        node: ast.AST | None,
        message: str,
        **evidence: Any,
    ) -> None:
        line = getattr(node, "lineno", None)
        if node is not None and "code" not in evidence:
            evidence["code"] = _src(node)[:200]
        self.findings.append(StaticFinding(rule, ftype, severity, line, message, evidence))

    # ------------------------------------------------------------ helpers
    def _expr_has(
        self, node: ast.AST, pred: Any, depth: int = 0, seen: set[str] | None = None
    ) -> bool:
        """True if ``pred`` holds for any sub-node, following variable assignments."""
        seen = seen if seen is not None else set()
        for sub in ast.walk(node):
            if pred(sub):
                return True
            if (
                isinstance(sub, ast.Name)
                and sub.id in self.assign
                and sub.id not in seen
                and depth < 6
            ):
                seen.add(sub.id)
                if self._expr_has(self.assign[sub.id], pred, depth + 1, seen):
                    return True
        return False

    @staticmethod
    def _is_positive_shift(n: ast.AST) -> bool:
        if not (isinstance(n, ast.Call) and _call_name(n) == "shift"):
            return False
        arg = n.args[0] if n.args else _kw(n, "periods")
        value = _const(arg) if arg is not None else 1  # .shift() defaults to 1
        return value is None or (isinstance(value, int | float) and value > 0)

    @staticmethod
    def _is_return_calc(n: ast.AST) -> bool:
        return isinstance(n, ast.Call) and _call_name(n) in {"pct_change", "diff"}

    # ------------------------------------------------------------ rules
    def rule_negative_shift(self) -> None:
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Call) and _call_name(n) == "shift":
                arg = n.args[0] if n.args else _kw(n, "periods")
                value = _const(arg)
                if isinstance(value, int | float) and value < 0:
                    self.add(
                        "negative_shift",
                        "lookahead",
                        "critical",
                        n,
                        f"shift({value}) moves future rows into the present: the value at "
                        f"date t is taken from date t+{abs(value)}.",
                        periods=value,
                    )
                elif (
                    value is None and isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub)
                ):
                    # shift(-n) with a variable: negative for any ordinary positive lookback.
                    self.add(
                        "negative_shift",
                        "lookahead",
                        "critical",
                        n,
                        f"shift({_src(arg)}) negates its argument, so for a positive value it "
                        "moves future rows into the present.",
                        periods=_src(arg),
                    )

    def rule_centered_rolling(self) -> None:
        for n in ast.walk(self.tree):
            is_window = isinstance(n, ast.Call) and _call_name(n) in {"rolling", "ewm"}
            if is_window and _const(_kw(n, "center")) is True:  # type: ignore[arg-type]
                self.add(
                    "centered_rolling",
                    "lookahead",
                    "critical",
                    n,
                    "rolling(center=True) centres the window on each date, so half "
                    "of every window lies in the future.",
                )

    def rule_backward_fill(self) -> None:
        for n in ast.walk(self.tree):
            if not isinstance(n, ast.Call):
                continue
            name = _call_name(n)
            method = _const(_kw(n, "method"))
            if name in {"bfill", "backfill"} or (
                name in {"fillna", "reindex", "interpolate"} and method in {"bfill", "backfill"}
            ):
                self.add(
                    "backward_fill",
                    "lookahead",
                    "high",
                    n,
                    "Backward fill copies the next available value into earlier gaps, so "
                    "a missing value is replaced with information from the future.",
                )
            elif name == "interpolate" and _const(_kw(n, "limit_direction")) in {
                "backward",
                "both",
            }:
                self.add(
                    "backward_fill",
                    "lookahead",
                    "high",
                    n,
                    "interpolate(limit_direction='backward'/'both') uses later values to "
                    "fill earlier gaps.",
                )

    def rule_same_bar_execution(self) -> None:
        for n in ast.walk(self.tree):
            if not (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult)):
                continue
            for sig, ret in ((n.left, n.right), (n.right, n.left)):
                sig_names, ret_names = _names(sig), _names(ret)
                looks_signal = any(_SIGNAL_NAME.search(x) for x in sig_names)
                looks_return = self._expr_has(ret, self._is_return_calc) or any(
                    _RETURN_NAME.search(x) for x in ret_names
                )
                if not (looks_signal and looks_return):
                    continue
                if any(_RETURN_NAME.search(x) for x in sig_names):
                    continue  # e.g. returns * returns: not a position × return product
                lagged = self._expr_has(sig, self._is_positive_shift)
                # A return computed with shift(-1) is a *forward* return: pairing it with an
                # unlagged signal is the correct convention, so it is not flagged here.
                forward_ret = self._expr_has(
                    ret, lambda x: isinstance(x, ast.Call) and _call_name(x) == "shift"
                )
                if not lagged and not forward_ret:
                    self.add(
                        "same_bar_execution",
                        "lookahead",
                        "high",
                        n,
                        "Positions are multiplied by same-day returns without a lag: the "
                        "signal uses the close of day t and is also paid the return that "
                        "ends at that same close. Shift positions by at least one bar.",
                    )
                    return  # one finding is enough; later lines usually repeat the pattern

    def rule_fit_before_split(self) -> None:
        fits: list[ast.Call] = []
        split_lines: list[int] = []
        split_sources: set[str] = set()
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Call):
                name = _call_name(n)
                if name in {"fit", "fit_transform"} and isinstance(n.func, ast.Attribute):
                    fits.append(n)
                elif name in {"train_test_split", "TimeSeriesSplit"}:
                    split_lines.append(n.lineno)
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    for nm in _names(t):
                        if _TRAIN_NAME.search(nm):
                            split_lines.append(n.lineno)
                            # The dataset a training subset was cut from, e.g. `frame` in
                            # `train = frame[dates < split_date]`.
                            split_sources.update(
                                x for x in _names(n.value) if not _TRAIN_NAME.search(x)
                            )
        first_split = min(split_lines) if split_lines else None
        for call in sorted(fits, key=lambda c: c.lineno):
            arg_names = set().union(*[_names(a) for a in call.args]) if call.args else set()
            if any(_TRAIN_NAME.search(x) for x in arg_names):
                continue  # fitted on something explicitly named as training data
            on_parent = sorted(arg_names & split_sources)
            if first_split is None or call.lineno < first_split or on_parent:
                if first_split is None:
                    why = "no train/test split exists in the code"
                elif call.lineno < first_split:
                    why = f"the data is only split later (line {first_split})"
                else:
                    why = (
                        f"a training subset exists (line {first_split}) but the model is "
                        f"fitted on the unsplit data '{on_parent[0]}'"
                    )
                self.add(
                    "fit_before_split",
                    "data_leakage",
                    "high",
                    call,
                    f".{_call_name(call)}() is applied to the full dataset — {why}. "
                    "Statistics of the test period (means, variances, fitted "
                    "coefficients) leak into the training period.",
                )
                return

    def rule_current_universe(self) -> None:
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Call):
                text = _src(n)
                if _CURRENT_LIST.search(text):
                    self.add(
                        "current_universe",
                        "survivorship",
                        "high",
                        n,
                        "The universe is built from a current index constituent list. "
                        "Stocks that were removed from the index (often after falling) "
                        "are missing from the whole backtest.",
                    )
                    return
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.List | ast.Tuple | ast.Set):
                targets = set().union(*[_names(t) for t in n.targets])
                values = [_const(e) for e in n.value.elts]
                tickers = [v for v in values if isinstance(v, str) and _TICKER.match(v)]
                if len(tickers) >= 5 and any(_UNIVERSE_NAME.search(t) for t in targets):
                    self.add(
                        "current_universe",
                        "survivorship",
                        "high",
                        n,
                        f"A hard-coded list of {len(tickers)} tickers is used as the "
                        "universe. A list chosen today contains only companies that "
                        "survived until today.",
                        n_tickers=len(tickers),
                        code=_src(n)[:120],
                    )
                    return

    def _grid_size_of_dict(self, node: ast.AST) -> int | None:
        if not isinstance(node, ast.Dict) or not node.values:
            return None
        size = 1
        for v in node.values:
            if isinstance(v, ast.List | ast.Tuple | ast.Set):
                size *= max(len(v.elts), 1)
            elif isinstance(v, ast.Call) and _call_name(v) == "range":
                size *= max(self._range_len(v), 1)
            else:
                return None
        return size

    @staticmethod
    def _range_len(call: ast.Call) -> int:
        vals = [_const(a) for a in call.args]
        if not vals or any(not isinstance(v, int) for v in vals):
            return 1
        return len(range(*vals))

    def _iter_len(self, node: ast.AST) -> int | None:
        if isinstance(node, ast.Name) and node.id in self.assign:
            node = self.assign[node.id]
        if isinstance(node, ast.List | ast.Tuple | ast.Set):
            return len(node.elts)
        if isinstance(node, ast.Call) and _call_name(node) == "range":
            return self._range_len(node)
        if isinstance(node, ast.Call) and _call_name(node) in {"arange", "linspace"}:
            vals = [_const(a) for a in node.args]
            if _call_name(node) == "linspace" and len(vals) >= 3 and isinstance(vals[2], int):
                return vals[2]
            if (
                _call_name(node) == "arange"
                and all(isinstance(v, int | float) for v in vals)
                and vals
            ):
                start, stop, step = (
                    (0, vals[0], 1)
                    if len(vals) == 1
                    else (vals[0], vals[1], vals[2] if len(vals) > 2 else 1)
                )
                return max(int((stop - start) / step), 0) if step else None
        return None

    def rule_parameter_grid(self) -> None:
        best: tuple[int, ast.AST, str] | None = None

        def consider(size: int | None, node: ast.AST, how: str) -> None:
            nonlocal best
            if size and size > 1 and (best is None or size > best[0]):
                best = (size, node, how)

        for n in ast.walk(self.tree):
            if isinstance(n, ast.Assign):
                names = set().union(*[_names(t) for t in n.targets])
                if any(re.search(r"grid|param", x, re.I) for x in names):
                    consider(self._grid_size_of_dict(n.value), n, "parameter dictionary")
            if isinstance(n, ast.Call):
                if _call_name(n) == "product":
                    size = 1
                    for a in n.args:
                        ln = self._iter_len(a)
                        if ln is None:
                            size = 0
                            break
                        size *= ln
                    consider(size, n, "itertools.product")
                pg = _kw(n, "param_grid")
                if pg is not None:
                    node = self.assign.get(pg.id, pg) if isinstance(pg, ast.Name) else pg
                    consider(self._grid_size_of_dict(node), n, "param_grid argument")
            if isinstance(n, ast.For):
                # nested for-loops over literal ranges/lists
                size, cur, depth = 1, n, 0
                while isinstance(cur, ast.For):
                    ln = self._iter_len(cur.iter)
                    if ln is None:
                        break
                    size *= ln
                    depth += 1
                    inner = [s for s in cur.body if isinstance(s, ast.For)]
                    if not inner:
                        break
                    cur = inner[0]
                if depth >= 2:
                    consider(size, n, f"{depth} nested loops")
        if best is None:
            return
        size, node, how = best
        severity = "medium" if size > GRID_WARN_THRESHOLD else "info"
        self.add(
            "parameter_grid",
            "overfitting",
            severity,
            node,
            f"{size} parameter combinations are tried ({how}). The best of {size} "
            "backtests looks good by chance alone; its Sharpe ratio must be deflated for "
            "the number of trials.",
            n_combinations=size,
        )

    def rule_unadjusted_prices(self) -> None:
        # Docstrings are prose, not code: a loader whose docstring *mentions* "Adj Close"
        # but reads "Close" must still be flagged.
        docstrings = {
            id(stmt.value)
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            for stmt in node.body[:1]
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        }
        consts = {
            n.value
            for n in ast.walk(self.tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings
        }
        for n in ast.walk(self.tree):
            raw_download = isinstance(n, ast.Call) and _const(_kw(n, "auto_adjust")) is False
            if raw_download and not any("adj" in c.lower() for c in consts):
                self.add(
                    "unadjusted_prices",
                    "unadjusted_prices",
                    "medium",
                    n,
                    "Prices are downloaded with auto_adjust=False and no adjusted "
                    "column is used: splits, bonuses and dividends appear as fake "
                    "price moves.",
                )
                return
        loads_data = any(
            isinstance(n, ast.Call)
            and _call_name(n) in {"read_csv", "read_parquet", "download", "read_excel", "history"}
            for n in ast.walk(self.tree)
        )
        uses_close = any(
            isinstance(n, ast.Subscript) and _const(n.slice) in {"Close", "close", "CLOSE"}
            for n in ast.walk(self.tree)
        )
        if loads_data and uses_close and not any("adj" in c.lower() for c in consts):
            node = next(
                n
                for n in ast.walk(self.tree)
                if isinstance(n, ast.Subscript) and _const(n.slice) in {"Close", "close", "CLOSE"}
            )
            self.add(
                "unadjusted_prices",
                "unadjusted_prices",
                "medium",
                node,
                "The raw 'Close' column of self-loaded data is used. Unless that file is "
                "already adjusted, corporate actions will show up as large fake returns.",
            )

    def rule_missing_costs(self) -> None:
        computes_pnl = False
        for n in ast.walk(self.tree):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
                names = _names(n)
                has_sig = any(_SIGNAL_NAME.search(x) for x in names)
                has_ret = self._expr_has(n, self._is_return_calc) or any(
                    _RETURN_NAME.search(x) for x in names
                )
                if has_sig and has_ret:
                    computes_pnl = True
                    pnl_node = n
                    break
        if not computes_pnl:
            return
        identifiers = {n.id for n in ast.walk(self.tree) if isinstance(n, ast.Name)}
        identifiers |= {n.attr for n in ast.walk(self.tree) if isinstance(n, ast.Attribute)}
        identifiers |= {n.arg for n in ast.walk(self.tree) if isinstance(n, ast.arg)}
        if not any(_COST_WORD.search(x) for x in identifiers):
            self.add(
                "missing_costs",
                "missing_costs",
                "medium",
                pnl_node,
                "The code computes strategy returns but has no transaction-cost, "
                "commission or slippage term. In India a delivery round trip costs about "
                "0.3% before market impact.",
            )

    def run(self) -> list[StaticFinding]:
        for rule in (
            self.rule_negative_shift,
            self.rule_centered_rolling,
            self.rule_backward_fill,
            self.rule_same_bar_execution,
            self.rule_fit_before_split,
            self.rule_current_universe,
            self.rule_parameter_grid,
            self.rule_unadjusted_prices,
            self.rule_missing_costs,
        ):
            rule()
        return sorted(self.findings, key=lambda f: (SEVERITY_ORDER[f.severity], f.line_no or 0))


def analyze_source(source: str) -> list[StaticFinding]:
    """Run every static rule. Raises SyntaxError if the code does not parse."""
    return _Analyzer(ast.parse(source), source).run()


def extract_param_grid(source: str) -> dict[str, list[Any]] | None:
    """Safely read a module-level ``PARAM_GRID = {...}`` literal (never executes code)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PARAM_GRID" for t in node.targets
        ):
            try:
                grid = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                return None
            if isinstance(grid, dict) and all(
                isinstance(k, str) and isinstance(v, list | tuple) and v for k, v in grid.items()
            ):
                return {k: list(v) for k, v in grid.items()}
    return None
