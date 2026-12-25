"""Read/write access to market data in Postgres.

Writers are used by ingestion jobs; readers return plain pandas objects for the engine.
The engine never sees a database session (see DECISIONS.md D-001).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.data_layer.calendar import TradingCalendar
from backend.data_layer.universe import IndexMembership, MembershipInterval
from backend.db.market import (
    AdjustedPrice,
    CorporateAction,
    EarningsEvent,
    IngestionRun,
    MacroSeries,
    NewsItem,
    PriceDaily,
    Stock,
    TradingCalendarDay,
)
from backend.db.market import (
    IndexMembership as IndexMembershipRow,
)
from backend.db.upsert import upsert


def _clean(v: Any) -> Any:
    """numpy/pandas scalars -> plain Python, NaN -> None (DB drivers want natives)."""
    if v is None:
        return None
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime() if v.tzinfo else v.date()
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


class MarketStore:
    def __init__(self, session: Session):
        self.s = session

    # ================================================================ writers
    def upsert_stocks(self, df: pd.DataFrame) -> int:
        cols = ["symbol", "isin", "name", "sector", "industry", "exchange"]
        # Columns missing from `df` arrive as all-NaN floats; make them object columns so
        # text defaults can be filled in without a dtype clash.
        frame = df.reindex(columns=cols).astype(object)
        frame["exchange"] = frame["exchange"].where(frame["exchange"].notna(), "NSE")
        return upsert(self.s, Stock.__table__, _records(frame), ["symbol"])

    def upsert_raw_prices(self, symbol: str, df: pd.DataFrame, source: str) -> int:
        frame = df.reset_index()[["date", "open", "high", "low", "close", "volume"]]
        frame.insert(0, "symbol", symbol)
        frame["source"] = source
        return upsert(self.s, PriceDaily.__table__, _records(frame), ["symbol", "date", "source"])

    def upsert_corporate_actions(self, df: pd.DataFrame, source: str) -> int:
        cols = [
            "symbol",
            "ex_date",
            "action_type",
            "ratio_num",
            "ratio_den",
            "dividend_amount",
            "description",
        ]
        frame = df.reindex(columns=cols).copy()
        frame["source"] = source
        # Several dividends with the same ex-date in one feed are summed into one event.
        frame = frame.drop_duplicates(subset=["symbol", "ex_date", "action_type"], keep="last")
        return upsert(
            self.s,
            CorporateAction.__table__,
            _records(frame),
            ["symbol", "ex_date", "action_type", "source"],
        )

    def replace_adjusted_prices(self, symbol: str, adjusted: pd.DataFrame, source: str) -> int:
        self.s.query(AdjustedPrice).filter(AdjustedPrice.symbol == symbol).delete()
        frame = pd.DataFrame(
            {
                "symbol": symbol,
                "date": adjusted.index,
                "adj_open": adjusted["open"].to_numpy(),
                "adj_high": adjusted["high"].to_numpy(),
                "adj_low": adjusted["low"].to_numpy(),
                "adj_close": adjusted["close"].to_numpy(),
                "adj_volume": adjusted["volume"].to_numpy(),
                "adj_factor": adjusted["adj_factor"].to_numpy(),
                "source": source,
            }
        )
        return upsert(self.s, AdjustedPrice.__table__, _records(frame), ["symbol", "date"])

    def upsert_macro(self, name: str, series: pd.Series, source: str) -> int:
        s = series.dropna()
        frame = pd.DataFrame(
            {"series_name": name, "date": s.index, "value": s.to_numpy(), "source": source}
        )
        return upsert(self.s, MacroSeries.__table__, _records(frame), ["series_name", "date"])

    def replace_calendar(self, sessions: pd.DatetimeIndex) -> int:
        self.s.query(TradingCalendarDay).delete()
        rows = [{"date": d.date(), "is_trading_day": True} for d in sessions]
        return upsert(self.s, TradingCalendarDay.__table__, rows, ["date"])

    def replace_membership(self, membership: IndexMembership) -> int:
        self.s.query(IndexMembershipRow).filter(
            IndexMembershipRow.index_name == membership.index_name
        ).delete()
        rows = [
            {
                "index_name": i.index_name,
                "symbol": i.symbol,
                "start_date": i.start,
                "end_date": i.end,
            }
            for i in membership.intervals
        ]
        for r in rows:
            self.s.add(IndexMembershipRow(**r))
        return len(rows)

    def upsert_earnings(self, df: pd.DataFrame, source: str) -> int:
        cols = [
            "symbol",
            "period_end",
            "announced_at",
            "available_from",
            "revenue",
            "net_profit",
            "eps",
            "eps_estimate",
            "surprise_pct",
        ]
        frame = df.reindex(columns=cols).copy()
        frame["source"] = source
        return upsert(
            self.s, EarningsEvent.__table__, _records(frame), ["symbol", "announced_at", "source"]
        )

    def upsert_news(self, df: pd.DataFrame) -> int:
        cols = ["symbol", "published_at", "headline", "url", "source", "embedding"]
        return upsert(self.s, NewsItem.__table__, _records(df.reindex(columns=cols)), ["url"])

    def log_ingestion(
        self, job: str, started_at: dt.datetime, status: str, details: dict[str, Any]
    ) -> None:
        self.s.add(
            IngestionRun(
                job=job,
                started_at=started_at,
                finished_at=dt.datetime.now(dt.UTC),
                status=status,
                details=details,
            )
        )

    # ================================================================ readers
    def adjusted_panel(
        self,
        symbols: Iterable[str] | None = None,
        start: dt.date | None = None,
        end: dt.date | None = None,
        field: str = "adj_close",
    ) -> pd.DataFrame:
        """Wide (date × symbol) frame of an adjusted field."""
        col = getattr(AdjustedPrice, field)
        q = select(AdjustedPrice.date, AdjustedPrice.symbol, col)
        if symbols is not None:
            q = q.where(AdjustedPrice.symbol.in_(list(symbols)))
        if start is not None:
            q = q.where(AdjustedPrice.date >= start)
        if end is not None:
            q = q.where(AdjustedPrice.date <= end)
        rows = self.s.execute(q).all()
        if not rows:
            return pd.DataFrame()
        long = pd.DataFrame(rows, columns=["date", "symbol", "value"])
        wide = long.pivot(index="date", columns="symbol", values="value").sort_index()
        wide.index = pd.DatetimeIndex(wide.index)
        return wide

    def raw_prices(self, symbol: str, source: str | None = None) -> pd.DataFrame:
        q = select(PriceDaily).where(PriceDaily.symbol == symbol)
        if source:
            q = q.where(PriceDaily.source == source)
        rows = self.s.execute(q).scalars().all()
        df = pd.DataFrame(
            [
                {
                    "date": r.date,
                    "open": r.open,
                    "high": r.high,
                    "low": r.low,
                    "close": r.close,
                    "volume": r.volume,
                    "source": r.source,
                }
                for r in rows
            ]
        )
        if df.empty:
            return df
        return df.set_index(pd.DatetimeIndex(df.pop("date"), name="date")).sort_index()

    def corporate_actions(self, symbol: str) -> pd.DataFrame:
        rows = (
            self.s.execute(select(CorporateAction).where(CorporateAction.symbol == symbol))
            .scalars()
            .all()
        )
        return pd.DataFrame(
            [
                {
                    "symbol": r.symbol,
                    "ex_date": pd.Timestamp(r.ex_date),
                    "action_type": r.action_type,
                    "ratio_num": r.ratio_num,
                    "ratio_den": r.ratio_den,
                    "dividend_amount": r.dividend_amount,
                    "source": r.source,
                    "description": r.description,
                }
                for r in rows
            ],
            columns=[
                "symbol",
                "ex_date",
                "action_type",
                "ratio_num",
                "ratio_den",
                "dividend_amount",
                "source",
                "description",
            ],
        )

    def macro(
        self, name: str, start: dt.date | None = None, end: dt.date | None = None
    ) -> pd.Series:
        q = select(MacroSeries.date, MacroSeries.value).where(MacroSeries.series_name == name)
        if start:
            q = q.where(MacroSeries.date >= start)
        if end:
            q = q.where(MacroSeries.date <= end)
        rows = self.s.execute(q.order_by(MacroSeries.date)).all()
        return pd.Series(
            [r.value for r in rows],
            index=pd.DatetimeIndex([r.date for r in rows], name="date"),
            name=name,
        )

    def calendar(self) -> TradingCalendar:
        days = (
            self.s.execute(
                select(TradingCalendarDay.date)
                .where(TradingCalendarDay.is_trading_day)
                .order_by(TradingCalendarDay.date)
            )
            .scalars()
            .all()
        )
        return TradingCalendar(days)

    def membership(self, index_name: str, coverage_start: dt.date | None = None) -> IndexMembership:
        rows = (
            self.s.execute(
                select(IndexMembershipRow).where(IndexMembershipRow.index_name == index_name)
            )
            .scalars()
            .all()
        )
        return IndexMembership(
            index_name,
            [MembershipInterval(r.index_name, r.symbol, r.start_date, r.end_date) for r in rows],
            coverage_start,
        )

    def earnings(self, symbols: Iterable[str] | None = None) -> pd.DataFrame:
        q = select(EarningsEvent)
        if symbols is not None:
            q = q.where(EarningsEvent.symbol.in_(list(symbols)))
        rows = self.s.execute(q).scalars().all()
        return pd.DataFrame(
            [
                {
                    "symbol": r.symbol,
                    "announced_at": r.announced_at,
                    "available_from": pd.Timestamp(r.available_from),
                    "eps": r.eps,
                    "eps_estimate": r.eps_estimate,
                    "surprise_pct": r.surprise_pct,
                }
                for r in rows
            ],
            columns=[
                "symbol",
                "announced_at",
                "available_from",
                "eps",
                "eps_estimate",
                "surprise_pct",
            ],
        )

    def stocks(self) -> pd.DataFrame:
        rows = self.s.execute(select(Stock)).scalars().all()
        return pd.DataFrame(
            [
                {
                    "symbol": r.symbol,
                    "name": r.name,
                    "industry": r.industry,
                    "sector": r.sector,
                    "isin": r.isin,
                }
                for r in rows
            ],
            columns=["symbol", "name", "industry", "sector", "isin"],
        )

    def news(self, symbol: str, limit: int = 50) -> pd.DataFrame:
        rows = (
            self.s.execute(
                select(NewsItem)
                .where(NewsItem.symbol == symbol)
                .order_by(NewsItem.published_at.desc())
                .limit(limit)
            )
            .scalars()
            .all()
        )
        return pd.DataFrame(
            [
                {
                    "published_at": r.published_at,
                    "headline": r.headline,
                    "url": r.url,
                    "source": r.source,
                }
                for r in rows
            ],
            columns=["published_at", "headline", "url", "source"],
        )

    def freshness(self) -> dict[str, Any]:
        """Latest date per dataset + last ingestion status, for /data/freshness."""
        last_price = self.s.execute(select(func.max(AdjustedPrice.date))).scalar()
        n_symbols = self.s.execute(select(func.count(func.distinct(AdjustedPrice.symbol)))).scalar()
        macro_rows = self.s.execute(
            select(MacroSeries.series_name, func.max(MacroSeries.date)).group_by(
                MacroSeries.series_name
            )
        ).all()
        last_earn = self.s.execute(select(func.max(EarningsEvent.available_from))).scalar()
        last_news = self.s.execute(select(func.max(NewsItem.published_at))).scalar()
        runs = (
            self.s.execute(select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(10))
            .scalars()
            .all()
        )
        return {
            "prices_last_date": last_price.isoformat() if last_price else None,
            "n_symbols_with_prices": n_symbols,
            "macro_last_dates": {name: d.isoformat() for name, d in macro_rows},
            "earnings_last_available": last_earn.isoformat() if last_earn else None,
            "news_last_published": last_news.isoformat() if last_news else None,
            "recent_ingestions": [
                {
                    "job": r.job,
                    "status": r.status,
                    "started_at": r.started_at.isoformat(),
                    "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                }
                for r in runs
            ],
        }
