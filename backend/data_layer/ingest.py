"""Ingestion jobs (run by the worker / CLI, never inside a request handler).

    uv run python -m backend.data_layer.ingest seed --years 10
    uv run python -m backend.data_layer.ingest daily            # incremental, after market close
    uv run python -m backend.data_layer.ingest prices --symbols TCS INFY --years 2

Pipeline per symbol:
1. fetch raw prices from the first working source in `PRICE_SOURCES` (fallbacks on failure);
2. cache the raw frame to Parquet, upsert into `prices_daily`;
3. reconcile against an independent source (yfinance) via daily returns;
4. apply corporate actions (+ manual adjustments) -> `adjusted_prices`;
5. flag unexplained >35% daily moves (usually a missed bonus/split/demerger).
Every run is logged to `ingestion_runs` with per-symbol outcomes. Failures are logged and the
run is marked "partial"; nothing is silently skipped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import requests

from backend.core.config import get_settings
from backend.core.db import get_engine, get_sessionmaker
from backend.core.http import configure_tls
from backend.core.logging import configure_logging
from backend.data_layer.adjust import adjust_prices, detect_unexplained_jumps
from backend.data_layer.cache import ParquetCache
from backend.data_layer.calendar import TradingCalendar
from backend.data_layer.fundamentals import compute_available_from
from backend.data_layer.reconcile import reconcile_closes
from backend.data_layer.sources.base import DataSourceError, IndexSource, PriceSource
from backend.data_layer.sources.factors_source import fetch_iima_factors
from backend.data_layer.sources.nse_source import (
    JugaadPriceSource,
    NselibCorporateActionSource,
    NselibIndexSource,
    NselibPriceSource,
)
from backend.data_layer.sources.yfinance_source import (
    YFinanceIndexSource,
    YFinancePriceSource,
    fetch_earnings_dates,
)
from backend.data_layer.store import MarketStore
from backend.data_layer.universe import IndexMembership

log = logging.getLogger("h0.ingest")

PRICE_SOURCE_REGISTRY: dict[str, type[PriceSource]] = {
    "nselib": NselibPriceSource,
    "jugaad": JugaadPriceSource,
    "yfinance": YFinancePriceSource,
}

# NSE sector indices we store (used by Module C sector regressions).
SECTOR_INDICES = [
    "NIFTY IT",
    "NIFTY BANK",
    "NIFTY AUTO",
    "NIFTY FMCG",
    "NIFTY PHARMA",
    "NIFTY METAL",
    "NIFTY ENERGY",
    "NIFTY FINANCIAL SERVICES",
    "NIFTY REALTY",
    "NIFTY INFRASTRUCTURE",
    "NIFTY HEALTHCARE INDEX",
    "NIFTY MEDIA",
    "NIFTY CONSUMER DURABLES",
    "NIFTY SERVICES SECTOR",
    "NIFTY COMMODITIES",
]
# niftyindices "Industry" -> the sector index used as that stock's sector benchmark.
INDUSTRY_TO_SECTOR_INDEX = {
    "Information Technology": "NIFTY IT",
    "Financial Services": "NIFTY FINANCIAL SERVICES",
    "Automobile and Auto Components": "NIFTY AUTO",
    "Fast Moving Consumer Goods": "NIFTY FMCG",
    "Healthcare": "NIFTY HEALTHCARE INDEX",
    "Metals & Mining": "NIFTY METAL",
    "Oil Gas & Consumable Fuels": "NIFTY ENERGY",
    "Power": "NIFTY ENERGY",
    "Construction Materials": "NIFTY INFRASTRUCTURE",
    "Construction": "NIFTY INFRASTRUCTURE",
    "Capital Goods": "NIFTY INFRASTRUCTURE",
    "Telecommunication": "NIFTY SERVICES SECTOR",
    "Services": "NIFTY SERVICES SECTOR",
    "Consumer Services": "NIFTY SERVICES SECTOR",
    "Consumer Durables": "NIFTY CONSUMER DURABLES",
    "Realty": "NIFTY REALTY",
    "Media Entertainment & Publication": "NIFTY MEDIA",
    "Chemicals": "NIFTY COMMODITIES",
    "Textiles": "NIFTY COMMODITIES",
}


@dataclass
class RunReport:
    job: str
    started_at: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.UTC))
    details: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "ok" if not self.failures else "partial"


def _aliases() -> dict[str, str]:
    """new_symbol -> old_symbol."""
    p = get_settings().reference_data_dir / "symbol_aliases.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    return dict(zip(df["new_symbol"], df["old_symbol"], strict=True))


def _price_sources() -> list[PriceSource]:
    names = get_settings().price_sources
    unknown = [n for n in names if n not in PRICE_SOURCE_REGISTRY]
    if unknown:
        raise ValueError(f"unknown price sources in config: {unknown}")
    return [PRICE_SOURCE_REGISTRY[n]() for n in names]


def resume_start(existing: pd.DatetimeIndex, start: dt.date, overlap_days: int = 7) -> dt.date:
    """Where to start fetching, given the dates already stored.

    If stored history already reaches back to ``start`` we refetch only the last
    ``overlap_days`` (to pick up late corrections) plus anything new; otherwise the full
    range. This makes every job resumable and is what keeps the daily job cheap.
    """
    if len(existing) == 0 or existing.min().date() > start + dt.timedelta(days=10):
        return start
    return max(start, existing.max().date() - dt.timedelta(days=overlap_days))


# ====================================================================== prices
def fetch_with_fallback(
    symbol: str, start: dt.date, end: dt.date, sources: list[PriceSource]
) -> tuple[pd.DataFrame, PriceSource]:
    """First source that returns data wins; every failure is logged."""
    errors = []
    for src in sources:
        try:
            df = src.fetch_daily_prices(symbol, start, end)
            return df, src
        except DataSourceError as exc:
            log.warning("price source %s failed for %s: %s", src.name, symbol, exc)
            errors.append(str(exc))
    raise DataSourceError(f"all price sources failed for {symbol}: {errors}")


def fetch_symbol_history(
    symbol: str, start: dt.date, end: dt.date, sources: list[PriceSource]
) -> tuple[pd.DataFrame, str]:
    """Fetch history, splicing in the pre-rename symbol when the current one starts late."""
    df, src = fetch_with_fallback(symbol, start, end, sources)
    old = _aliases().get(symbol)
    first = df.index.min().date()
    if old and first > start + dt.timedelta(days=30):
        try:
            older, _ = fetch_with_fallback(old, start, first - dt.timedelta(days=1), sources)
            df = pd.concat([older, df]).sort_index()
            df = df[~df.index.duplicated(keep="last")]
            log.info(
                "%s: spliced %d rows of history from former symbol %s", symbol, len(older), old
            )
        except DataSourceError as exc:
            log.warning("%s: could not fetch history under former symbol %s: %s", symbol, old, exc)
    return df, src.name


def ingest_prices(
    store: MarketStore, symbols: list[str], start: dt.date, end: dt.date, report: RunReport
) -> None:
    sources = [s for s in _price_sources() if not s.split_adjusted] or _price_sources()
    yf_src = YFinancePriceSource()
    cache = ParquetCache()
    per_symbol: dict[str, Any] = {}
    for i, sym in enumerate(symbols, 1):
        stored = store.raw_prices(sym)
        if not stored.empty:
            stored = stored[stored["source"] != yf_src.name]
        full_start = start
        start = resume_start(stored.index, full_start)
        try:
            raw, src_name = fetch_symbol_history(sym, start, end, sources)
        except DataSourceError as exc:
            if not stored.empty and stored.index.max().date() < end - dt.timedelta(days=30):
                # Already-ingested history that simply ends (delisted): nothing new to fetch.
                per_symbol[sym] = {"skipped": f"history ends {stored.index.max().date()}"}
                start = full_start
                continue
            # Last resort: Yahoo (split-adjusted, so stored under its own source name).
            try:
                raw, src_name = yf_src.fetch_daily_prices(sym, start, end), yf_src.name
            except DataSourceError:
                report.failures.append(f"prices:{sym}")
                per_symbol[sym] = {"error": str(exc)[:300]}
                start = full_start
                continue
        cache.write(raw, src_name, "prices", f"{sym}_{start}_{end}")
        store.upsert_raw_prices(sym, raw, src_name)
        info: dict[str, Any] = {
            "source": src_name,
            "rows": len(raw),
            "first": str(raw.index.min().date()),
            "last": str(raw.index.max().date()),
        }
        if src_name != yf_src.name:
            try:
                yf = yf_src.fetch_daily_prices(sym, start, end)
                cache.write(yf, yf_src.name, "prices", f"{sym}_{start}_{end}")
                rec = reconcile_closes(
                    raw["close"], yf["close"], symbol=sym, source_a=src_name, source_b=yf_src.name
                )
                info["reconciliation"] = rec.summary()
                if not rec.ok:
                    log.warning(
                        "%s: %s vs yfinance disagree on %d days", sym, src_name, rec.n_unexplained
                    )
            except DataSourceError as exc:
                info["reconciliation"] = {"error": str(exc)[:200]}
        per_symbol[sym] = info
        store.s.commit()
        if raw.index.max().date() < end - dt.timedelta(days=10):
            info["ends_early"] = str(raw.index.max().date())
        log.info("[%d/%d] %s: %d rows from %s", i, len(symbols), sym, len(raw), src_name)
        start = full_start
        time.sleep(get_settings().nse_request_delay_s)
    report.details["prices"] = per_symbol


def ingest_corporate_actions(
    store: MarketStore, symbols: list[str], start: dt.date, end: dt.date, report: RunReport
) -> None:
    try:
        actions = NselibCorporateActionSource().fetch_corporate_actions(start, end)
    except DataSourceError as exc:
        log.error("corporate actions unavailable: %s", exc)
        report.failures.append("corporate_actions")
        return
    ParquetCache().write(
        actions.astype({"ex_date": "datetime64[ns]"}), "nse", "corporate_actions", f"{start}_{end}"
    )
    old_to_new = {old: new for new, old in _aliases().items()}
    actions["symbol"] = actions["symbol"].replace(old_to_new)
    # Unhandled actions (rights, demergers, schemes) are stored too: demergers get an
    # estimated factor in rebuild_adjusted, and the rest stay visible for manual review.
    mine = actions[actions["symbol"].isin(symbols)]
    unhandled = mine[mine["action_type"] == "unhandled"]
    store.upsert_corporate_actions(mine, source="nse")
    store.s.commit()
    report.details["corporate_actions"] = {
        "n_actions": len(mine),
        "by_type": mine["action_type"].value_counts().to_dict(),
        "unhandled": unhandled[["symbol", "ex_date", "description"]].astype(str).to_dict("records"),
    }


def demerger_adjustments(raw: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Estimated price factors for demergers, as split-style rows adjust.py understands.

    A demerger hands shareholders shares of a new company, so the parent's price drops by the
    value spun off — a mechanical drop, not a loss. NSE holds a special pre-open session on
    the ex-date to discover the ex-demerger price, so

        factor = ex-date open / previous close

    is the market's own estimate of the fraction of value that stayed with the parent. It also
    contains that night's ordinary price move (noise of about 1%), which is small next to the
    alternative of treating a 40% mechanical drop as a real return.
    """
    rows = []
    if actions.empty or "description" not in actions.columns:
        return pd.DataFrame(
            columns=["ex_date", "action_type", "ratio_num", "ratio_den", "dividend_amount"]
        )
    is_demerger = (actions["action_type"] == "unhandled") & actions["description"].fillna(
        ""
    ).str.contains("demerger", case=False)
    for ex_date in pd.to_datetime(actions.loc[is_demerger, "ex_date"]).unique():
        before = raw.index[raw.index < ex_date]
        if ex_date not in raw.index or before.empty:
            continue
        factor = float(raw.loc[ex_date, "open"]) / float(raw.loc[before[-1], "close"])
        if not 0.05 < factor < 1.0:  # a demerger can only remove value; otherwise skip
            log.warning("demerger %s: implausible factor %.3f, not applied", ex_date.date(), factor)
            continue
        rows.append(
            {
                "ex_date": ex_date,
                "action_type": "split",
                "ratio_num": 1.0 / factor,
                "ratio_den": 1.0,
                "dividend_amount": None,
            }
        )
    return pd.DataFrame(
        rows, columns=["ex_date", "action_type", "ratio_num", "ratio_den", "dividend_amount"]
    )


def _manual_adjustments(symbol: str) -> pd.DataFrame:
    p = get_settings().reference_data_dir / "manual_adjustments.csv"
    df = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["symbol", "ex_date", "factor"])
    df = df[df["symbol"] == symbol]
    # A manual factor f is expressed as a "split" with ratio 1/f so adjust.py handles it uniformly.
    return pd.DataFrame(
        {
            "ex_date": pd.to_datetime(df["ex_date"]),
            "action_type": "split",
            "ratio_num": 1.0 / df["factor"].astype(float),
            "ratio_den": 1.0,
            "dividend_amount": None,
        }
    )


def rebuild_adjusted(store: MarketStore, symbols: list[str], report: RunReport) -> None:
    jumps: dict[str, list[str]] = {}
    demergers: dict[str, list[dict[str, Any]]] = {}
    for sym in symbols:
        raw_all = store.raw_prices(sym)
        if raw_all.empty:
            continue
        # Prefer an exchange (raw) source; Yahoo data is already split-adjusted.
        preferred = [s for s in get_settings().price_sources if s != "yfinance"] + ["yfinance"]
        src = next(s for s in preferred if (raw_all["source"] == s).any())
        raw = raw_all[raw_all["source"] == src].drop(columns="source")
        actions = store.corporate_actions(sym)
        if src == "yfinance":
            actions = actions[actions["action_type"] == "dividend"]  # splits already applied
        manual = _manual_adjustments(sym)
        # A reviewed manual factor for a date takes precedence over the estimate.
        demerged = demerger_adjustments(raw, actions)
        demerged = demerged[~demerged["ex_date"].isin(manual["ex_date"])]
        if len(demerged):
            demergers[sym] = [
                {
                    "ex_date": str(pd.Timestamp(r.ex_date).date()),
                    "factor": round(1 / r.ratio_num, 4),
                }
                for r in demerged.itertuples()
            ]
        # Concatenate only non-empty frames; a stock with no actions at all keeps an empty one.
        parts = [df for df in (actions, manual, demerged) if not df.empty]
        if parts:
            actions = pd.concat(parts, ignore_index=True)
        adjusted = adjust_prices(raw, actions)
        store.replace_adjusted_prices(sym, adjusted, src)
        bad = detect_unexplained_jumps(raw["close"], actions)
        if len(bad):
            jumps[sym] = [str(d.date()) for d in bad]
            log.warning(
                "%s: unexplained >35%% moves on %s — check corporate actions", sym, jumps[sym]
            )
        store.s.commit()
    report.details["unexplained_jumps"] = jumps
    report.details["estimated_demerger_factors"] = demergers


# ====================================================================== indices / macro
def _index_with_fallback(name: str, start: dt.date, end: dt.date) -> tuple[pd.Series, str]:
    sources: list[IndexSource] = [NselibIndexSource(), YFinanceIndexSource()]
    errors = []
    for src in sources:
        try:
            return src.fetch_index_close(name, start, end), src.name
        except DataSourceError as exc:
            errors.append(str(exc))
            log.warning("index source %s failed for %s: %s", src.name, name, exc)
    raise DataSourceError(f"all index sources failed for {name}: {errors}")


def ingest_indices_and_calendar(
    store: MarketStore, start: dt.date, end: dt.date, report: RunReport
) -> TradingCalendar | None:
    cache = ParquetCache()
    out: dict[str, Any] = {}
    calendar = None
    for name in ["NIFTY 50", "INDIA VIX", *SECTOR_INDICES]:
        fetch_from = resume_start(store.macro(name).index, start)
        try:
            s, src = _index_with_fallback(name, fetch_from, end)
        except DataSourceError as exc:
            report.failures.append(f"index:{name}")
            out[name] = {"error": str(exc)[:200]}
            continue
        cache.write(s, src, "index", f"{name}_{fetch_from}_{end}")
        store.upsert_macro(name, s, src)
        out[name] = {"source": src, "rows": len(s), "last": str(s.index.max().date())}
        if name == "NIFTY 50":
            # Rebuild from the *full* stored history, not just this (possibly incremental) fetch.
            store.s.flush()
            calendar = TradingCalendar.from_observed(
                store.macro("NIFTY 50"), get_settings().reference_data_dir / "nse_holidays.csv"
            )
            store.replace_calendar(calendar.sessions)
        store.s.commit()
    try:
        usd = YFinanceIndexSource().fetch_index_close("USDINR", start, end)
        store.upsert_macro("USDINR", usd, "yfinance")
        out["USDINR"] = {"source": "yfinance", "rows": len(usd)}
    except DataSourceError as exc:
        report.failures.append("macro:USDINR")
        out["USDINR"] = {"error": str(exc)[:200]}
    try:
        factors, vintage = fetch_iima_factors()
        cache.write(factors, "iima", "factors", vintage)
        for col in factors.columns:
            store.upsert_macro(col, factors[col], "iima")
        out["IIMA"] = {"vintage": vintage, "last": str(factors.index.max().date())}
    except DataSourceError as exc:
        report.failures.append("factors:IIMA")
        out["IIMA"] = {"error": str(exc)[:200]}
    store.s.commit()
    report.details["indices"] = out
    return calendar


# ====================================================================== universe / earnings
def refresh_constituents(store: MarketStore, report: RunReport) -> pd.DataFrame:
    """Download the current NIFTY 50 list; update the snapshot file and the stocks table."""
    configure_tls()
    ref = get_settings().reference_data_dir
    url = "https://niftyindices.com/IndexConstituent/ind_nifty50list.csv"
    snap_path = ref / "nifty50_constituents.csv"
    try:
        resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        snap = pd.read_csv(io.StringIO(resp.text))
        snap.to_csv(snap_path, index=False)
    except (requests.RequestException, pd.errors.ParserError) as exc:
        log.warning("could not refresh constituents (%s); using committed snapshot", exc)
        snap = pd.read_csv(snap_path)
    stocks = pd.DataFrame(
        {
            "symbol": snap["Symbol"].str.strip(),
            "name": snap["Company Name"],
            "industry": snap["Industry"],
            "sector": snap["Industry"].map(INDUSTRY_TO_SECTOR_INDEX),
            "isin": snap["ISIN Code"],
        }
    )
    store.upsert_stocks(stocks)
    store.s.commit()
    report.details["constituents"] = {"n": len(stocks)}
    return stocks


def ingest_membership(store: MarketStore, report: RunReport) -> IndexMembership:
    membership = IndexMembership.from_reference("NIFTY 50")
    store.replace_membership(membership)
    # Historical members missing from today's snapshot still need a stocks row.
    known = set(store.stocks()["symbol"])
    missing = sorted(membership.all_symbols() - known)
    if missing:
        store.upsert_stocks(pd.DataFrame({"symbol": missing}))
    store.s.commit()
    report.details["membership"] = {
        "n_intervals": len(membership.intervals),
        "n_symbols_ever": len(membership.all_symbols()),
    }
    return membership


def ingest_earnings(
    store: MarketStore, symbols: list[str], calendar: TradingCalendar, report: RunReport
) -> None:
    done, failed = 0, []
    for sym in symbols:
        try:
            ev = fetch_earnings_dates(sym)
        except DataSourceError as exc:
            failed.append(sym)
            log.warning("earnings %s: %s", sym, exc)
            continue
        # Cache the raw feed first, then keep only events that fall inside our calendar.
        ParquetCache().write(ev.astype({"announced_at": str}), "yfinance", "earnings", sym)
        available = compute_available_from(ev["announced_at"], calendar)
        ev = ev[available.notna()].copy()
        if ev.empty:
            continue
        ev["available_from"] = available[available.notna()].dt.date
        ev = ev.rename(columns={"eps_actual": "eps"})
        store.upsert_earnings(ev, "yfinance")
        store.s.commit()
        done += 1
    report.details["earnings"] = {"ok": done, "failed": failed}
    if failed:
        report.failures.append(f"earnings:{len(failed)}")


# ====================================================================== entry points
def run_job(job: str, symbols: list[str] | None, years: float) -> RunReport:
    configure_tls()
    report = RunReport(job=job)
    end = dt.date.today()
    start = end - dt.timedelta(days=int(365.25 * years))
    session = get_sessionmaker()()
    store = MarketStore(session)
    try:
        if job in {"seed", "daily"}:
            refresh_constituents(store, report)
            membership = ingest_membership(store, report)
            universe = sorted(membership.all_symbols())
            calendar = ingest_indices_and_calendar(store, start, end, report)
            ingest_prices(store, universe, start, end, report)
            ingest_corporate_actions(store, universe, start, end, report)
            rebuild_adjusted(store, universe, report)
            if calendar is not None:
                ingest_earnings(store, universe, calendar, report)
        elif job == "prices":
            universe = symbols or sorted(IndexMembership.from_reference().all_symbols())
            ingest_prices(store, universe, start, end, report)
            ingest_corporate_actions(store, universe, start, end, report)
            rebuild_adjusted(store, universe, report)
        elif job == "indices":
            ingest_indices_and_calendar(store, start, end, report)
        elif job == "adjust":
            universe = symbols or sorted(IndexMembership.from_reference().all_symbols())
            rebuild_adjusted(store, universe, report)
        elif job == "earnings":
            universe = symbols or sorted(IndexMembership.from_reference().all_symbols())
            ingest_earnings(store, universe, store.calendar(), report)
        else:
            raise ValueError(f"unknown job {job}")
    except Exception as exc:
        report.failures.append(f"fatal:{type(exc).__name__}: {exc}")
        log.exception("ingestion job %s failed", job)
        session.rollback()
    finally:
        store.log_ingestion(
            job,
            report.started_at,
            "failed" if any(f.startswith("fatal") for f in report.failures) else report.status,
            {**report.details, "failures": report.failures},
        )
        session.commit()
        session.close()
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="H0 data ingestion")
    parser.add_argument("job", choices=["seed", "daily", "prices", "indices", "adjust", "earnings"])
    parser.add_argument("--symbols", nargs="*")
    parser.add_argument("--years", type=float, default=10.0)
    args = parser.parse_args(argv)
    configure_logging(get_settings().log_level)
    years = 0.1 if args.job == "daily" else args.years
    report = run_job(args.job, args.symbols, years)
    log.info("job %s finished: %s; failures=%s", args.job, report.status, report.failures)
    get_engine().dispose()


if __name__ == "__main__":
    main()
