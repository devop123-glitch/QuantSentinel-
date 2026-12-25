"""Read-only stock queries for the API (search, profile, price history with events)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd
from sqlalchemy import or_, select
from sqlalchemy.orm import Session, sessionmaker

from backend.data_layer.store import MarketStore
from backend.data_layer.universe import IndexMembership
from backend.db.market import Stock


class StockQueries:
    def __init__(self, session_factory: sessionmaker[Session]):
        self._sf = session_factory

    def search(self, q: str, limit: int = 20) -> list[dict[str, Any]]:
        term = f"%{q.strip().upper()}%"
        with self._sf() as s:
            rows = s.execute(
                select(Stock)
                .where(or_(Stock.symbol.ilike(term), Stock.name.ilike(term)))
                .order_by(Stock.symbol)
                .limit(limit)
            ).scalars()
            return [
                {"symbol": r.symbol, "name": r.name, "industry": r.industry, "sector": r.sector}
                for r in rows
            ]

    def profile(self, symbol: str, years: float = 5.0) -> dict[str, Any] | None:
        """Stock details, adjusted price history, earnings markers and index memberships."""
        symbol = symbol.upper()
        with self._sf() as s:
            stock = s.execute(select(Stock).where(Stock.symbol == symbol)).scalar_one_or_none()
            if stock is None:
                return None
            store = MarketStore(s)
            start = dt.date.today() - dt.timedelta(days=int(365.25 * years))
            prices = store.adjusted_panel([symbol], start=start)
            earnings = store.earnings([symbol])
            news = store.news(symbol, limit=15)
            info = {
                "symbol": stock.symbol,
                "name": stock.name,
                "industry": stock.industry,
                "sector_index": stock.sector,
                "isin": stock.isin,
            }
        memberships = []
        try:
            m = IndexMembership.from_reference("NIFTY 50")
            if symbol in m.members_as_of(dt.date.today()):
                memberships.append("NIFTY 50")
        except (OSError, KeyError, ValueError):
            pass
        series = prices[symbol].dropna() if symbol in prices.columns else pd.Series(dtype=float)
        step = max(1, len(series) // 750)
        thin = series.iloc[::step]
        ev = earnings.sort_values("available_from") if not earnings.empty else earnings
        ev = ev[ev["available_from"] >= pd.Timestamp(start)] if not ev.empty else ev
        return {
            **info,
            "index_memberships": memberships,
            "prices": [
                {"date": d.strftime("%Y-%m-%d"), "close": round(float(v), 2)}
                for d, v in thin.items()
            ],
            "data_through": series.index[-1].strftime("%Y-%m-%d") if len(series) else None,
            "earnings": [
                {
                    "date": pd.Timestamp(r.available_from).strftime("%Y-%m-%d"),
                    "eps": r.eps,
                    "eps_estimate": r.eps_estimate,
                    "surprise_pct": r.surprise_pct,
                }
                for r in ev.itertuples()
            ],
            "news": [
                {
                    "published_at": pd.Timestamp(r.published_at).isoformat(),
                    "headline": r.headline,
                    "url": r.url,
                    "source": r.source,
                }
                for r in news.itertuples()
            ],
        }
