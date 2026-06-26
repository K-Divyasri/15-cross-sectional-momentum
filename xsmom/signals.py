"""Cross-sectional signals — momentum, short-term reversal, and a blend.

A *cross-sectional* signal ranks assets against each other on the same day, rather
than asking "is this asset's own series trending?". All signals here are computed
from past prices only; the back-test holds positions strictly forward, so there's
no lookahead.
"""

from __future__ import annotations

import pandas as pd


def momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Classic 12-1 momentum: trailing return that **skips the most recent month**.

    Skipping the last ~21 sessions avoids contaminating momentum with the
    short-term reversal effect — the two signals are deliberately separated.
    """
    return prices.shift(skip) / prices.shift(lookback) - 1.0


def reversal(prices: pd.DataFrame, lookback: int = 21) -> pd.DataFrame:
    """Short-term reversal: the *negative* of the last month's return.

    Recent winners tend to give a little back, so we rank them low.
    """
    return -(prices / prices.shift(lookback) - 1.0)


def cross_sectional_z(signal: pd.DataFrame) -> pd.DataFrame:
    """Standardize each row (date) across assets: (x - mean) / std.

    Puts every signal on the same scale so they can be blended fairly.
    """
    mu = signal.mean(axis=1)
    sd = signal.std(axis=1).replace(0.0, pd.NA)
    return signal.sub(mu, axis=0).div(sd, axis=0)


def combined(prices: pd.DataFrame, mom_lookback: int = 252, mom_skip: int = 21,
             rev_lookback: int = 21, w_mom: float = 0.5) -> pd.DataFrame:
    """Equal-ish z-score blend of momentum and reversal (both risk-on oriented)."""
    m = cross_sectional_z(momentum(prices, mom_lookback, mom_skip))
    r = cross_sectional_z(reversal(prices, rev_lookback))
    return w_mom * m + (1.0 - w_mom) * r


SIGNALS = {
    "Momentum (12-1)": lambda px: momentum(px),
    "Short-term reversal": lambda px: reversal(px),
    "Combined (mom+rev)": lambda px: combined(px),
}


def build_signal(name: str, prices: pd.DataFrame) -> pd.DataFrame:
    if name not in SIGNALS:
        raise KeyError(f"Unknown signal {name!r}. Choose from {list(SIGNALS)}.")
    return SIGNALS[name](prices)
