"""Background worker: daily data ingestion and the watchlist re-check.

    uv run python -m backend.worker            # run forever, once per trading day
    uv run python -m backend.worker --once     # run the daily cycle now and exit

Every weekday at ``WORKER_RUN_AT_IST`` (default 16:30 IST, after the 15:30 NSE close and the
publication of the day's prices) it
1. ingests the day's data incrementally (`ingest daily`), and
2. re-tests every previously supported claim (`run_watchlist`).

External data is only ever fetched here, never inside an API request handler. The loop is a
plain sleep-until-next-run: one job a day does not need a queue, and it keeps the worker free
of extra infrastructure. (On an exchange holiday the ingestion simply finds no new rows.)
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time
from zoneinfo import ZoneInfo

from backend.agents.watchlist import run_watchlist
from backend.core.config import get_settings
from backend.core.db import get_engine, get_sessionmaker
from backend.core.logging import configure_logging
from backend.data_layer.ingest import run_job
from backend.data_layer.market_data import CompositeMarketData, DbMarketData, SyntheticMarketData
from backend.data_layer.stock_context import DbStockContext
from backend.db.research_store import DbResearchStore

log = logging.getLogger("h0.worker")
IST = ZoneInfo("Asia/Kolkata")


def next_run_time(now: dt.datetime, run_at: dt.time) -> dt.datetime:
    """The next weekday occurrence of ``run_at`` (IST) strictly after ``now``."""
    local = now.astimezone(IST)
    candidate = local.replace(hour=run_at.hour, minute=run_at.minute, second=0, microsecond=0)
    if candidate <= local:
        candidate += dt.timedelta(days=1)
    while candidate.weekday() >= 5:  # Saturday / Sunday
        candidate += dt.timedelta(days=1)
    return candidate


def daily_cycle() -> dict[str, object]:
    settings = get_settings()
    report = run_job("daily", None, years=0.1)
    log.info("daily ingestion: %s (failures: %s)", report.status, report.failures)
    sf = get_sessionmaker()
    results = run_watchlist(
        DbResearchStore(sf),
        CompositeMarketData(DbMarketData(sf), SyntheticMarketData(seed=settings.engine_seed)),
        DbStockContext(sf, refresh_news=False),
        seed=settings.engine_seed,
    )
    return {
        "ingestion": report.status,
        "failures": report.failures,
        "rechecked": len(results),
        "weakened": sum(r.weakened for r in results),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="H0 background worker")
    parser.add_argument("--once", action="store_true", help="run one daily cycle and exit")
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    if args.once:
        log.info("daily cycle result: %s", daily_cycle())
        get_engine().dispose()
        return
    hour, minute = (int(x) for x in settings.worker_run_at_ist.split(":"))
    run_at = dt.time(hour, minute)
    while True:
        target = next_run_time(dt.datetime.now(dt.UTC), run_at)
        wait = (target - dt.datetime.now(IST)).total_seconds()
        log.info(
            "next daily cycle at %s IST (in %.1f h)", target.strftime("%Y-%m-%d %H:%M"), wait / 3600
        )
        time.sleep(max(wait, 1.0))
        try:
            log.info("daily cycle result: %s", daily_cycle())
        except Exception:
            log.exception("daily cycle failed; will retry at the next scheduled time")


if __name__ == "__main__":
    main()
