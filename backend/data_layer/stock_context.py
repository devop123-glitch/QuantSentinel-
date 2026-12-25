"""Everything Module C needs to know about one stock, behind a small provider protocol."""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.data_layer.sources.base import DataSourceError
from backend.data_layer.store import MarketStore
from backend.data_layer.universe import IndexMembership
from backend.db.market import Stock

log = logging.getLogger(__name__)


class StockUnavailable(RuntimeError):
    pass


@dataclass
class StockContext:
    symbol: str
    name: str | None
    industry: str | None
    sector_index: str | None
    returns: pd.Series  # daily returns from adjusted closes
    market_returns: pd.Series  # NIFTY 50
    sector_returns: pd.Series | None
    vix: pd.Series | None  # level
    usdinr: pd.Series | None  # level
    factors: pd.DataFrame | None  # IIMA SMB / HML / WML daily returns
    earnings: pd.DataFrame  # available_from, surprise_pct, eps, eps_estimate
    news: list[dict[str, Any]]
    index_memberships: list[str]
    snapshot: str
    notes: list[str] = field(default_factory=list)

    @property
    def data_through(self) -> str:
        return self.returns.dropna().index[-1].strftime("%Y-%m-%d")

    def summary(self) -> dict[str, Any]:
        r = self.returns.dropna()
        return {
            "symbol": self.symbol,
            "name": self.name,
            "industry": self.industry,
            "sector_index": self.sector_index,
            "index_memberships": self.index_memberships,
            "data_from": r.index[0].strftime("%Y-%m-%d"),
            "data_through": self.data_through,
            "n_sessions": len(r),
            "n_earnings_events": len(self.earnings),
            "n_news_headlines": len(self.news),
            "has_sector_index": self.sector_returns is not None,
            "has_india_vix": self.vix is not None,
            "has_usdinr": self.usdinr is not None,
            "factor_data_through": (
                self.factors.dropna().index[-1].strftime("%Y-%m-%d")
                if self.factors is not None and not self.factors.dropna().empty
                else None
            ),
            "snapshot": self.snapshot,
            "notes": self.notes,
        }


class StockContextProvider(Protocol):
    def load(self, symbol: str) -> StockContext: ...


class DbStockContext:
    def __init__(self, session_factory: sessionmaker[Session], refresh_news: bool = True):
        self._sf = session_factory
        self.refresh_news = refresh_news

    def _maybe_refresh_news(self, store: MarketStore, symbol: str, name: str | None) -> None:
        """Fetch headlines if we have none from the last 24 hours. Runs in the background
        worker thread of a lens run, never in a request handler."""
        if not self.refresh_news:
            return
        existing = store.news(symbol, limit=1)
        if not existing.empty:
            age = dt.datetime.now(dt.UTC) - pd.Timestamp(existing["published_at"].iloc[0])
            if age < dt.timedelta(hours=24):
                return
        from backend.data_layer.sources.rss_source import fetch_news

        try:
            store.upsert_news(fetch_news(symbol, name))
            store.s.commit()
        except DataSourceError as exc:
            log.warning("news refresh failed for %s: %s", symbol, exc)
            store.s.rollback()

    def load(self, symbol: str) -> StockContext:
        symbol = symbol.upper()
        with self._sf() as s:
            stock = s.execute(select(Stock).where(Stock.symbol == symbol)).scalar_one_or_none()
            if stock is None:
                raise StockUnavailable(f"unknown stock {symbol}")
            store = MarketStore(s)
            prices = store.adjusted_panel([symbol])
            if prices.empty or symbol not in prices.columns:
                raise StockUnavailable(f"no price data for {symbol}")
            market = store.macro("NIFTY 50")
            sector = store.macro(stock.sector) if stock.sector else pd.Series(dtype=float)
            vix = store.macro("INDIA VIX")
            usdinr = store.macro("USDINR")
            factors = pd.DataFrame(
                {k: store.macro(f"IIMA_{k}") for k in ("SMB", "HML", "WML")}
            ).dropna(how="all")
            earnings = store.earnings([symbol])
            self._maybe_refresh_news(store, symbol, stock.name)
            news = store.news(symbol, limit=25)
            info = (stock.name, stock.industry, stock.sector)
        px = prices[symbol].dropna()
        notes = []
        if market.empty:
            raise StockUnavailable("NIFTY 50 index history has not been ingested")
        # Align on NSE sessions (the index's own trading days).
        px = px.reindex(market.index.intersection(px.index))
        memberships = []
        try:
            if symbol in IndexMembership.from_reference("NIFTY 50").members_as_of(dt.date.today()):
                memberships.append("NIFTY 50")
        except (OSError, KeyError, ValueError):
            pass
        if earnings.empty:
            notes.append("No earnings announcements available for this stock.")
        if factors.empty:
            notes.append("IIMA factor data is not available.")
        return StockContext(
            symbol=symbol,
            name=info[0],
            industry=info[1],
            sector_index=info[2],
            returns=px.pct_change().rename(symbol),
            market_returns=market.pct_change().rename("market"),
            sector_returns=sector.pct_change().rename("sector") if not sector.empty else None,
            vix=vix if not vix.empty else None,
            usdinr=usdinr if not usdinr.empty else None,
            factors=factors if not factors.empty else None,
            earnings=earnings.sort_values("available_from").reset_index(drop=True),
            news=[
                {
                    "headline": r.headline,
                    "published_at": pd.Timestamp(r.published_at).strftime("%Y-%m-%d"),
                    "source": r.source,
                }
                for r in news.itertuples()
            ],
            index_memberships=memberships,
            snapshot=f"postgres:{symbol}:prices_through={px.index[-1].date()}",
            notes=notes,
        )


class SyntheticStockContext:
    """A simulated stock with known properties, for tests and offline demos.

    Planted: market beta ``beta``; sector loading 0.4; an abnormal return of
    ``earnings_reaction`` on days with a positive earnings surprise (and its negative on
    negative surprises); **no** exposure to USD/INR or India VIX beyond the market.
    """

    def __init__(
        self,
        seed: int = 0,
        n_days: int = 2200,
        beta: float = 0.8,
        earnings_reaction: float = 0.03,
        news: list[dict[str, Any]] | None = None,
    ):
        self.seed, self.n_days, self.beta = seed, n_days, beta
        self.earnings_reaction = earnings_reaction
        self.news = news or []

    def load(self, symbol: str) -> StockContext:
        rng = np.random.default_rng(self.seed)
        n = self.n_days
        dates = pd.bdate_range("2017-01-02", periods=n)
        m = rng.normal(0.0004, 0.01, n)
        sector_specific = rng.normal(0, 0.006, n)
        sector = 0.9 * m + sector_specific
        r = 0.0001 + self.beta * m + 0.4 * sector_specific + rng.normal(0, 0.012, n)
        ev_pos = np.arange(320, n - 30, 63) + rng.integers(-3, 4, len(np.arange(320, n - 30, 63)))
        surprise = rng.normal(0, 3, len(ev_pos))
        surprise[np.abs(surprise) < 0.3] = 0.5
        r[ev_pos] += np.sign(surprise) * self.earnings_reaction
        usd = 70 * np.exp(np.cumsum(rng.normal(0.0001, 0.003, n)))
        vix = 15 * np.exp(np.cumsum(rng.normal(0, 0.04, n) - 2.0 * (m - 0.0004)) * 0.2)
        factors = pd.DataFrame(
            rng.normal(0, 0.005, (n, 3)), index=dates, columns=["SMB", "HML", "WML"]
        )
        earnings = pd.DataFrame(
            {
                "symbol": symbol,
                "available_from": dates[ev_pos],
                "surprise_pct": surprise,
                "eps": 10.0,
                "eps_estimate": 10.0,
            }
        )
        return StockContext(
            symbol=symbol.upper(),
            name=f"{symbol.title()} (synthetic)",
            industry="Synthetic",
            sector_index="SYNTHETIC SECTOR",
            returns=pd.Series(r, index=dates, name=symbol),
            market_returns=pd.Series(m, index=dates, name="market"),
            sector_returns=pd.Series(sector, index=dates, name="sector"),
            vix=pd.Series(vix, index=dates, name="INDIA VIX"),
            usdinr=pd.Series(usd, index=dates, name="USDINR"),
            factors=factors,
            earnings=earnings,
            news=self.news,
            index_memberships=["SYNTHETIC"],
            snapshot=f"synthetic-stock:{symbol}:seed={self.seed}",
            notes=["Simulated stock with known properties; not real market data."],
        )
