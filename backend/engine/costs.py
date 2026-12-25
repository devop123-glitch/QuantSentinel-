"""Indian equity transaction costs (NSE, delivery/CNC trades).

All rates are fractions of traded value. Statutory rates as of ``rates_as_of``:

| Component                    | Buy      | Sell     | Notes                               |
|------------------------------|----------|----------|-------------------------------------|
| Securities Transaction Tax   | 0.100%   | 0.100%   | delivery trades, both sides         |
| NSE transaction charge       | 0.00297% | 0.00297% | revised Oct-2024                    |
| SEBI turnover fee            | 0.0001%  | 0.0001%  | ₹10 per crore                       |
| Stamp duty                   | 0.015%   | —        | buy side only                       |
| Brokerage                    | 0        | 0        | discount brokers: free delivery     |
| GST                          | 18% on (brokerage + exchange charge + SEBI fee)  |
| Slippage / impact (assumed)  | 0.05%    | 0.05%    | model assumption, not statutory     |

A round trip therefore costs ~0.32% of traded value, dominated by STT and slippage. Short
legs of long–short portfolios are charged the same cash-market rates; in practice Indian
shorts over more than a day need stock futures or SLB, so long–short results are a
*statistical spread*, not a directly tradable return (see DECISIONS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class IndianCostModel:
    stt_rate: float = 0.001
    exchange_txn_rate: float = 0.0000297
    sebi_fee_rate: float = 0.000001
    stamp_duty_buy_rate: float = 0.00015
    brokerage_rate: float = 0.0
    gst_rate: float = 0.18
    slippage_rate: float = 0.0005
    multiplier: float = 1.0  # cost-stress factor (1x, 2x, 3x)
    rates_as_of: str = "2024-10-01"

    def _fees(self) -> float:
        taxable = self.brokerage_rate + self.exchange_txn_rate + self.sebi_fee_rate
        return taxable * (1 + self.gst_rate)

    @property
    def buy_rate(self) -> float:
        base = self.stt_rate + self.stamp_duty_buy_rate + self._fees() + self.slippage_rate
        return base * self.multiplier

    @property
    def sell_rate(self) -> float:
        return (self.stt_rate + self._fees() + self.slippage_rate) * self.multiplier

    @property
    def round_trip_rate(self) -> float:
        return self.buy_rate + self.sell_rate

    def cost(self, buy_value: float, sell_value: float) -> float:
        """Cost of buying ``buy_value`` and selling ``sell_value`` (same units as inputs)."""
        if buy_value < 0 or sell_value < 0:
            raise ValueError("traded values must be non-negative")
        return buy_value * self.buy_rate + sell_value * self.sell_rate

    def scaled(self, multiple: float) -> IndianCostModel:
        """Cost model with every component multiplied by ``multiple`` (for stress tests)."""
        if multiple < 0:
            raise ValueError("cost multiple must be non-negative")
        return replace(self, multiplier=self.multiplier * multiple)

    def as_dict(self) -> dict[str, float | str]:
        return {
            "buy_rate": self.buy_rate,
            "sell_rate": self.sell_rate,
            "round_trip_rate": self.round_trip_rate,
            "multiplier": self.multiplier,
            "rates_as_of": self.rates_as_of,
        }


ZERO_COSTS = IndianCostModel(
    stt_rate=0, exchange_txn_rate=0, sebi_fee_rate=0, stamp_duty_buy_rate=0, slippage_rate=0
)
