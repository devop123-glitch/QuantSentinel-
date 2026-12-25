"""Market data access for the agents: one object per universe with everything a test needs.

The graphs depend on the `MarketDataProvider` protocol, never on a database session, so the
same graph runs against Postgres in production and against synthetic data in tests and in
the evaluation benchmark.
"""

from __future__ import annotations

import datetime as dt
import threading
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

import pandas as pd
from sqlalchemy.orm import Session, sessionmaker

from backend.data_layer.fundamentals import surprise_panel
from backend.data_layer.store import MarketStore
from backend.data_layer.universe import IndexMembership
from backend.engine.signals import SIGNAL_REGISTRY, SignalInputs
from backend.engine.synthetic import make_market


class UniverseUnavailable(RuntimeError):
    """The requested universe has no (or not enough) data."""


@dataclass
class UniverseData:
    name: str
    prices: pd.DataFrame
    volume: pd.DataFrame | None
    market: pd.Series | None
    vix: pd.Series | None
    membership: pd.DataFrame | None  # point-in-time (date × symbol) mask; None = all eligible
    surprise: pd.DataFrame | None
    #: First date from which results are free of survivorship bias (None = from the start).
    coverage_start: dt.date | None
    #: Identifies the exact data used (stored with every result for reproducibility).
    snapshot: str
    notes: list[str] = field(default_factory=list)

    @property
    def data_start(self) -> dt.date:
        return self.prices.index[0].date()

    @property
    def data_end(self) -> dt.date:
        return self.prices.index[-1].date()

    def signal_inputs(self) -> SignalInputs:
        return SignalInputs(
            prices=self.prices, volume=self.volume, market=self.market, surprise=self.surprise
        )

    def available_signals(self) -> list[str]:
        inputs = self.signal_inputs()
        return [
            name
            for name, spec in SIGNAL_REGISTRY.items()
            if all(getattr(inputs, req) is not None for req in spec.requires)
        ]

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_symbols": int(self.prices.shape[1]),
            "data_start": str(self.data_start),
            "data_end": str(self.data_end),
            "coverage_start": str(self.coverage_start) if self.coverage_start else None,
            "available_signals": self.available_signals(),
            "snapshot": self.snapshot,
            "notes": self.notes,
        }


class MarketDataProvider(Protocol):
    def universes(self) -> list[str]: ...
    def load_universe(self, name: str) -> UniverseData: ...


class SyntheticMarketData:
    """Synthetic universes with known ground truth.

    - SYNTHETIC_NOISE: no predictability at all. Every claim should be rejected.
    - SYNTHETIC_MOMENTUM: a planted momentum effect. A momentum claim should be supported.
    They let anyone check the engine end-to-end without market data.
    """

    PLANTED: ClassVar[dict[str, dict[str, float]]] = {
        "SYNTHETIC_NOISE": {},
        "SYNTHETIC_MOMENTUM": {"momentum": 2.0},
    }

    def __init__(
        self,
        seed: int = 0,
        n_days: int = 2500,
        n_assets: int = 60,
        planted: dict[str, dict[str, float]] | None = None,
    ):
        self.seed, self.n_days, self.n_assets = seed, n_days, n_assets
        self.planted = planted if planted is not None else self.PLANTED

    def universes(self) -> list[str]:
        return list(self.planted)

    def load_universe(self, name: str) -> UniverseData:
        if name not in self.planted:
            raise UniverseUnavailable(f"unknown synthetic universe {name}")
        planted = self.planted[name]
        mk = make_market(
            self.n_days,
            self.n_assets,
            self.seed,
            momentum=planted.get("momentum", 0.0),
            low_vol=planted.get("low_vol", 0.0),
            reversal=planted.get("reversal", 0.0),
        )
        return UniverseData(
            name=name,
            prices=mk.prices,
            volume=mk.volume,
            market=mk.market,
            vix=mk.vix,
            membership=None,
            surprise=None,
            coverage_start=None,
            snapshot=f"synthetic:{name}:seed={self.seed}:days={self.n_days}:n={self.n_assets}",
            notes=["Simulated data with known properties; not real market prices."],
        )


class DbMarketData:
    """Real NSE data from Postgres. Panels are cached per data date (they change once a day)."""

    INDEX_UNIVERSES = ("NIFTY 50",)

    def __init__(self, session_factory: sessionmaker[Session]):
        self._sf = session_factory
        self._cache: dict[str, UniverseData] = {}
        self._lock = threading.Lock()

    def universes(self) -> list[str]:
        return list(self.INDEX_UNIVERSES)

    def load_universe(self, name: str) -> UniverseData:
        if name not in self.INDEX_UNIVERSES:
            raise UniverseUnavailable(f"universe {name} is not available")
        with self._sf() as session:
            store = MarketStore(session)
            fresh = store.freshness()
            last = fresh["prices_last_date"]
            if last is None:
                raise UniverseUnavailable(
                    f"no price data ingested for {name}; run "
                    "`python -m backend.data_layer.ingest seed` first"
                )
            key = f"{name}:{last}:{fresh['n_symbols_with_prices']}"
            with self._lock:
                if key in self._cache:
                    return self._cache[key]
            membership = IndexMembership.from_reference(name)
            symbols = sorted(membership.all_symbols())
            prices = store.adjusted_panel(symbols, field="adj_close")
            volume = store.adjusted_panel(symbols, field="adj_volume")
            market = store.macro(name)
            vix = store.macro("INDIA VIX")
            earnings = store.earnings(symbols)
        if prices.empty:
            raise UniverseUnavailable(f"no adjusted prices for {name}")
        # Keep only sessions on which the index itself printed (the trading calendar).
        if not market.empty:
            prices = prices.reindex(market.index.intersection(prices.index))
        volume = volume.reindex(index=prices.index, columns=prices.columns)
        notes = []
        missing = sorted(set(symbols) - set(prices.columns))
        if missing:
            notes.append(f"No price history for former/current members: {', '.join(missing)}.")
        surprise = None
        if not earnings.empty:
            surprise = surprise_panel(earnings, prices.index, list(prices.columns))
            first = pd.to_datetime(earnings["available_from"]).min().date()
            notes.append(f"Earnings-surprise data starts {first}.")
        data = UniverseData(
            name=name,
            prices=prices,
            volume=volume,
            market=market if not market.empty else None,
            vix=vix if not vix.empty else None,
            membership=membership.mask(prices.index, prices.columns),
            surprise=surprise,
            coverage_start=membership.coverage_start,
            snapshot=f"postgres:{name}:prices_through={last}:symbols={prices.shape[1]}",
            notes=notes,
        )
        with self._lock:
            self._cache = {key: data}  # keep only the newest snapshot
        return data


class CompositeMarketData:
    """Routes a universe name to the provider that serves it."""

    def __init__(self, *providers: MarketDataProvider):
        self._providers = providers

    def universes(self) -> list[str]:
        return [u for p in self._providers for u in p.universes()]

    def load_universe(self, name: str) -> UniverseData:
        for p in self._providers:
            if name in p.universes():
                return p.load_universe(name)
        raise UniverseUnavailable(f"universe {name} is not available")
