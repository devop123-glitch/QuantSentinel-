"""Market-data tables (spec section 6): stocks, prices, corporate actions, membership,
calendar, earnings, news, macro series, plus an ingestion log for data freshness."""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base
from backend.db.types import JSONType


class Stock(Base):
    __tablename__ = "stocks"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    isin: Mapped[str | None] = mapped_column(String(16))
    name: Mapped[str | None] = mapped_column(String(256))
    sector: Mapped[str | None] = mapped_column(String(128))
    industry: Mapped[str | None] = mapped_column(String(128))
    exchange: Mapped[str] = mapped_column(String(16), default="NSE")
    listing_date: Mapped[dt.date | None] = mapped_column(Date)
    delisting_date: Mapped[dt.date | None] = mapped_column(Date)


class PriceDaily(Base):
    """Raw (unadjusted) exchange prices, one row per (symbol, date, source)."""

    __tablename__ = "prices_daily"
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    date: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    source: Mapped[str] = mapped_column(String(16), primary_key=True)
    open: Mapped[float | None] = mapped_column(Float)
    high: Mapped[float | None] = mapped_column(Float)
    low: Mapped[float | None] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float | None] = mapped_column(Float)
    ingested_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (Index("ix_prices_daily_date_symbol", "date", "symbol"),)


class CorporateAction(Base):
    __tablename__ = "corporate_actions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    ex_date: Mapped[dt.date] = mapped_column(Date)
    action_type: Mapped[str] = mapped_column(String(16))
    ratio_num: Mapped[float | None] = mapped_column(Float)
    ratio_den: Mapped[float | None] = mapped_column(Float)
    dividend_amount: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16))
    description: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        UniqueConstraint("symbol", "ex_date", "action_type", "source", name="uq_corp_action"),
    )


class AdjustedPrice(Base):
    """Materialised from prices_daily + corporate_actions (see data_layer/adjust.py)."""

    __tablename__ = "adjusted_prices"
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    date: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    adj_open: Mapped[float | None] = mapped_column(Float)
    adj_high: Mapped[float | None] = mapped_column(Float)
    adj_low: Mapped[float | None] = mapped_column(Float)
    adj_close: Mapped[float] = mapped_column(Float)
    adj_volume: Mapped[float | None] = mapped_column(Float)
    adj_factor: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16))

    __table_args__ = (Index("ix_adjusted_prices_date_symbol", "date", "symbol"),)


class IndexMembership(Base):
    """Point-in-time index membership. end_date NULL = still a member; end_date is exclusive."""

    __tablename__ = "index_membership"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    index_name: Mapped[str] = mapped_column(String(64))
    symbol: Mapped[str] = mapped_column(String(32))
    start_date: Mapped[dt.date | None] = mapped_column(Date)  # NULL = member since before our data
    end_date: Mapped[dt.date | None] = mapped_column(Date)

    __table_args__ = (
        UniqueConstraint("index_name", "symbol", "start_date", name="uq_index_membership"),
        Index("ix_index_membership_lookup", "index_name", "start_date", "end_date"),
    )


class TradingCalendarDay(Base):
    __tablename__ = "trading_calendar"
    date: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    is_trading_day: Mapped[bool] = mapped_column(Boolean)


class EarningsEvent(Base):
    __tablename__ = "earnings_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    period_end: Mapped[dt.date | None] = mapped_column(Date)
    announced_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    # First session whose close can reflect the announcement (point-in-time key).
    available_from: Mapped[dt.date] = mapped_column(Date, index=True)
    revenue: Mapped[float | None] = mapped_column(Float)
    net_profit: Mapped[float | None] = mapped_column(Float)
    eps: Mapped[float | None] = mapped_column(Float)
    eps_estimate: Mapped[float | None] = mapped_column(Float)
    surprise_pct: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16))

    __table_args__ = (
        UniqueConstraint("symbol", "announced_at", "source", name="uq_earnings_event"),
    )


class NewsItem(Base):
    __tablename__ = "news_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    published_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    headline: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(String(1024), unique=True)
    source: Mapped[str] = mapped_column(String(128))
    # Stored as a JSON float array (pgvector is not in the stock postgres image; see D-016).
    embedding: Mapped[list[float] | None] = mapped_column(JSONType, nullable=True)


class MacroSeries(Base):
    """Daily macro/market series: index levels, India VIX, USD/INR, factor returns."""

    __tablename__ = "macro_series"
    series_name: Mapped[str] = mapped_column(String(64), primary_key=True)
    date: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    value: Mapped[float] = mapped_column(Float)
    source: Mapped[str | None] = mapped_column(String(16))


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True)
    job: Mapped[str] = mapped_column(String(64), index=True)
    started_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(16))  # running | ok | partial | failed
    details: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
