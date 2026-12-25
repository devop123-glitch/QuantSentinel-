"""Single-stock event study with the market model, Patell / BMP tests and a placebo test.

For each event with day-0 at position p (a trading day):
1. Estimate the market model r_t = a + b * m_t + e_t over the estimation window
   [p + est_start, p + est_end] (default [-250, -30]: well before the event, so the event
   itself cannot contaminate the "normal" return model).
2. Abnormal returns AR_t = r_t - (a + b m_t) over the event window [p + ev_start, p + ev_end].
3. CAR = sum of ARs.

Tests across events
- Patell (1976): standardise each AR by the estimation-window residual s.d. (with the
  prediction-error correction), sum within the window, sum across events; Z ~ N(0, 1).
- BMP (Boehmer, Musumeci & Poulsen 1991): cross-sectional t-test on the standardised CARs.
  Robust to event-induced variance increases, which make the Patell test over-reject.
  BMP is the primary test; Patell is reported alongside.

Placebo: draw many sets of random pseudo-event dates (same count, away from real events),
compute the mean CAR for each set, and locate the real mean CAR in that distribution. This
asks "how unusual is this reaction compared with ordinary days for this stock?" and needs no
distributional assumption.

Implementation: market-model fits for *every* candidate position are computed at once with
rolling sums (closed-form OLS), so a placebo with thousands of draws costs one pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class EventWindow:
    est_start: int = -250
    est_end: int = -30
    ev_start: int = -1
    ev_end: int = 5
    min_est_obs: int = 120

    def __post_init__(self) -> None:
        if not self.est_start < self.est_end < self.ev_start <= self.ev_end:
            raise ValueError("windows must satisfy est_start < est_end < ev_start <= ev_end")

    @property
    def event_length(self) -> int:
        return self.ev_end - self.ev_start + 1


@dataclass
class EventStudyResult:
    n_events: int
    mean_car: float
    median_car: float
    bmp_t: float
    bmp_p: float
    patell_z: float
    patell_p: float
    events: pd.DataFrame  # per event: date, alpha, beta, sigma, car, scar
    caar_path: pd.DataFrame  # by relative day: mean AR and cumulative mean AR
    window: EventWindow
    skipped: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "n_events": self.n_events,
            "mean_car": self.mean_car,
            "median_car": self.median_car,
            "bmp_t": self.bmp_t,
            "bmp_p": self.bmp_p,
            "patell_z": self.patell_z,
            "patell_p": self.patell_p,
            "window": vars(self.window),
            "skipped": self.skipped,
        }


@dataclass(frozen=True)
class PlaceboResult:
    actual_mean_car: float
    placebo_mean: float
    placebo_sd: float
    p_value: float  # two-sided, empirical
    n_draws: int
    seed: int
    distribution: np.ndarray  # the placebo mean CARs (for the histogram chart)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "actual_mean_car": self.actual_mean_car,
            "placebo_mean": self.placebo_mean,
            "placebo_sd": self.placebo_sd,
            "p_value": self.p_value,
            "n_draws": self.n_draws,
            "seed": self.seed,
        }


def _windowed_sum(a: np.ndarray, start_offsets: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Sum of a[p+lo .. p+hi] (inclusive) for each p, using a cumulative sum."""
    c = np.concatenate([[0.0], np.cumsum(a)])
    return c[start_offsets + hi + 1] - c[start_offsets + lo]


def market_model_car_all(
    stock: np.ndarray, market: np.ndarray, w: EventWindow
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CAR (and alpha, beta, sigma, n_est) for every position p where all windows fit.

    Returns arrays aligned to positions p = -w.est_start .. len - 1 - w.ev_end.
    Positions with too few valid estimation observations get NaN.
    """
    n = len(stock)
    ok = ~(np.isnan(stock) | np.isnan(market))
    y = np.where(ok, stock, 0.0)
    x = np.where(ok, market, 0.0)
    pos = np.arange(-w.est_start, n - w.ev_end)
    cnt = _windowed_sum(ok.astype(float), pos, w.est_start, w.est_end)
    sx = _windowed_sum(x, pos, w.est_start, w.est_end)
    sy = _windowed_sum(y, pos, w.est_start, w.est_end)
    sxx = _windowed_sum(x * x, pos, w.est_start, w.est_end)
    sxy = _windowed_sum(x * y, pos, w.est_start, w.est_end)
    syy = _windowed_sum(y * y, pos, w.est_start, w.est_end)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = cnt * sxx - sx * sx
        beta = (cnt * sxy - sx * sy) / denom
        alpha = (sy - beta * sx) / cnt
        sse = syy - alpha * sy - beta * sxy
        sigma = np.sqrt(np.maximum(sse, 0.0) / (cnt - 2))
    ev_cnt = _windowed_sum(ok.astype(float), pos, w.ev_start, w.ev_end)
    ev_y = _windowed_sum(y, pos, w.ev_start, w.ev_end)
    ev_x = _windowed_sum(x, pos, w.ev_start, w.ev_end)
    car = ev_y - ev_cnt * alpha - beta * ev_x
    bad = (cnt < w.min_est_obs) | (ev_cnt < w.event_length) | ~np.isfinite(beta)
    car[bad] = np.nan
    return pos, car, alpha, beta, sigma


def event_study(
    stock_returns: pd.Series,
    market_returns: pd.Series,
    event_dates: list[pd.Timestamp] | pd.DatetimeIndex,
    window: EventWindow | None = None,
) -> EventStudyResult:
    """Run the event study. ``event_dates`` are day-0 sessions (point-in-time reaction days)."""
    w = window or EventWindow()
    df = pd.concat({"r": stock_returns, "m": market_returns}, axis=1).sort_index()
    r, m = df["r"].to_numpy(float), df["m"].to_numpy(float)
    idx = df.index
    rows, ar_paths, skipped = [], [], []
    for d in pd.DatetimeIndex(event_dates):
        p = int(idx.searchsorted(d))
        if p >= len(idx) or idx[p] != d:
            skipped.append(f"{d.date()}: not a trading day in the return series")
            continue
        if p + w.est_start < 0 or p + w.ev_end >= len(idx):
            skipped.append(f"{d.date()}: not enough history or future data for the windows")
            continue
        est = slice(p + w.est_start, p + w.est_end + 1)
        ry, mx = r[est], m[est]
        ok = ~(np.isnan(ry) | np.isnan(mx))
        L = int(ok.sum())
        if w.min_est_obs > L:
            skipped.append(f"{d.date()}: only {L} estimation observations")
            continue
        beta, alpha = np.polyfit(mx[ok], ry[ok], 1)
        resid = ry[ok] - (alpha + beta * mx[ok])
        sigma = float(np.sqrt(resid @ resid / (L - 2)))
        ev = slice(p + w.ev_start, p + w.ev_end + 1)
        ar = r[ev] - (alpha + beta * m[ev])
        if np.isnan(ar).any():
            skipped.append(f"{d.date()}: missing returns inside the event window")
            continue
        mbar, sxx = mx[ok].mean(), ((mx[ok] - mx[ok].mean()) ** 2).sum()
        pred_var = sigma**2 * (1 + 1 / L + (m[ev] - mbar) ** 2 / sxx)
        sar = ar / np.sqrt(pred_var)
        car = float(ar.sum())
        scar = float(sar.sum() / np.sqrt(len(sar)))
        rows.append(
            {
                "date": d,
                "alpha": float(alpha),
                "beta": float(beta),
                "sigma": sigma,
                "n_est": L,
                "car": car,
                "scar": scar,
            }
        )
        ar_paths.append(ar)

    events = pd.DataFrame(rows, columns=["date", "alpha", "beta", "sigma", "n_est", "car", "scar"])
    rel_days = np.arange(w.ev_start, w.ev_end + 1)
    if not rows:
        empty_path = pd.DataFrame({"rel_day": rel_days, "mean_ar": np.nan, "caar": np.nan})
        return EventStudyResult(
            0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, events, empty_path, w, skipped
        )
    paths = np.vstack(ar_paths)
    mean_ar = paths.mean(axis=0)
    caar_path = pd.DataFrame({"rel_day": rel_days, "mean_ar": mean_ar, "caar": np.cumsum(mean_ar)})

    n = len(events)
    scar = events["scar"].to_numpy()
    if n >= 2 and scar.std(ddof=1) > 0:
        bmp_t = float(scar.mean() / (scar.std(ddof=1) / np.sqrt(n)))
        bmp_p = float(2 * stats.t.sf(abs(bmp_t), df=n - 1))
    else:
        bmp_t, bmp_p = np.nan, np.nan
    Ls = events["n_est"].to_numpy(float)
    patell_var = np.sum((Ls - 2) / (Ls - 4))
    patell_z = float(scar.sum() / np.sqrt(patell_var))
    patell_p = float(2 * stats.norm.sf(abs(patell_z)))
    return EventStudyResult(
        n_events=n,
        mean_car=float(events["car"].mean()),
        median_car=float(events["car"].median()),
        bmp_t=bmp_t,
        bmp_p=bmp_p,
        patell_z=patell_z,
        patell_p=patell_p,
        events=events,
        caar_path=caar_path,
        window=w,
        skipped=skipped,
    )


def placebo_test(
    stock_returns: pd.Series,
    market_returns: pd.Series,
    event_dates: list[pd.Timestamp] | pd.DatetimeIndex,
    actual_mean_car: float,
    *,
    window: EventWindow | None = None,
    n_draws: int = 2000,
    exclusion: int = 10,
    seed: int = 0,
) -> PlaceboResult:
    """Empirical distribution of mean CAR over random pseudo-event dates."""
    w = window or EventWindow()
    df = pd.concat({"r": stock_returns, "m": market_returns}, axis=1).sort_index()
    pos, car, *_ = market_model_car_all(df["r"].to_numpy(float), df["m"].to_numpy(float), w)
    real_pos = df.index.searchsorted(pd.DatetimeIndex(event_dates))
    near_real = np.zeros(len(df), dtype=bool)
    for p in real_pos:
        near_real[max(0, p - exclusion) : p + exclusion + 1] = True
    eligible = ~np.isnan(car) & ~near_real[pos]
    pool = car[eligible]
    k = len(pd.DatetimeIndex(event_dates))
    if k == 0 or pool.size < max(30, 2 * k):
        raise ValueError(f"placebo needs more eligible dates (have {pool.size}, events {k})")
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(pool, size=k, replace=False).mean() for _ in range(n_draws)])
    centred = draws - draws.mean()
    extreme = np.sum(np.abs(centred) >= abs(actual_mean_car - draws.mean()))
    p = float((1 + extreme) / (n_draws + 1))
    return PlaceboResult(
        actual_mean_car=float(actual_mean_car),
        placebo_mean=float(draws.mean()),
        placebo_sd=float(draws.std(ddof=1)),
        p_value=p,
        n_draws=n_draws,
        seed=seed,
        distribution=draws,
    )
