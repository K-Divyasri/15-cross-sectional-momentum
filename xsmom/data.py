"""Price panels: synthetic (offline) and Yahoo Finance.

Everything downstream takes a single wide DataFrame of close prices — rows are
trading days, columns are tickers. Returns and signals are derived from it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# A liquid, sector-spread default universe so cross-sectional ranking is meaningful.
DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA",
    "JPM", "BAC", "GS", "XOM", "CVX", "JNJ", "PFE", "UNH",
    "WMT", "HD", "PG", "KO", "DIS", "NFLX", "INTC", "AMD",
    "CSCO", "ORCL", "CAT", "BA", "GE", "NKE", "MCD",
]


def make_synthetic_panel(n_assets: int = 30, n_days: int = 1500, seed: int = 13,
                         start: str = "2017-01-01") -> pd.DataFrame:
    """A panel with faint, *findable* momentum and short-term reversal structure.

    Each asset's daily return is a sum of:
      - a shared market factor (so names co-move),
      - a slow random-walk drift (creates persistent winners/losers -> momentum),
      - a mean-reverting transient (recent run-ups give some back -> reversal),
      - idiosyncratic noise.

    Both effects are deliberately weak — the honest finding is that costs eat most
    of what the gross back-test promises.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    dates = pd.bdate_range(start=start, periods=n_days)

    # Shared market factor.
    market = rng.normal(0.06 * dt, 0.13 * np.sqrt(dt), n_days)

    rets = np.zeros((n_days, n_assets))
    betas = 0.6 + 0.8 * rng.random(n_assets)
    drift = rng.normal(0.0, 0.00025, n_assets)          # initial slow drift per asset
    transient = np.zeros(n_assets)                      # mean-reverting deviation
    kappa = 0.06                                        # reversal speed (~1 month half-life)

    for t in range(n_days):
        drift += rng.normal(0.0, 0.00007, n_assets)     # drift random-walks slowly
        drift = np.clip(drift, -0.0009, 0.0009)
        new_tr = (1 - kappa) * transient + rng.normal(0.0, 0.008, n_assets)
        d_tr = new_tr - transient                        # transient *change* hits returns
        transient = new_tr
        idio = rng.normal(0.0, 0.014, n_assets)
        rets[t] = betas * market[t] + drift + d_tr + idio

    prices = 100.0 * np.exp(np.cumsum(rets, axis=0))
    cols = [f"A{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(prices, index=dates, columns=cols)


def load_yfinance_panel(tickers: list[str] | None = None, period: str = "8y",
                        min_history: int = 400) -> pd.DataFrame:
    """Download adjusted closes for a universe and align them on a shared calendar.

    Tickers with too little history are dropped (cross-sectional ranking needs a
    common window). Raises if fewer than a handful of names survive.
    """
    import yfinance as yf

    tickers = tickers or DEFAULT_UNIVERSE
    raw = yf.download(tickers, period=period, interval="1d",
                      auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError("No data returned for the requested universe.")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close = close.dropna(axis=1, thresh=min_history).ffill().dropna()
    if close.shape[1] < 5:
        raise ValueError("Fewer than 5 tickers had enough history to rank.")
    close.index.name = "datetime"
    return close
