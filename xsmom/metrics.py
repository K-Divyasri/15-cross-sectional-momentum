"""Performance, information coefficient, and quantile-spread diagnostics.

These are the numbers that tell you whether a signal *ranks* well (IC, monotone
quantile spread) and whether trading it *pays* after costs (Sharpe, drawdown).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def perf_stats(daily_ret: pd.Series, turnover: pd.Series | None = None,
               rebalance: int = 21) -> dict:
    """Annualized performance summary for a daily return series."""
    r = daily_ret.dropna()
    if r.empty:
        return {}
    ann_ret = r.mean() * TRADING_DAYS
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    downside = r[r < 0].std() * np.sqrt(TRADING_DAYS)
    sortino = ann_ret / downside if downside > 0 else 0.0

    equity = (1.0 + r).cumprod()
    max_dd = float((equity / equity.cummax() - 1.0).min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0.0

    stats = {
        "CAGR": float((equity.iloc[-1]) ** (TRADING_DAYS / len(r)) - 1.0),
        "Ann. return": float(ann_ret),
        "Ann. vol": float(ann_vol),
        "Sharpe": float(sharpe),
        "Sortino": float(sortino),
        "Max drawdown": max_dd,
        "Calmar": float(calmar),
        "Hit rate": float((r > 0).mean()),
    }
    if turnover is not None and not turnover.empty:
        rebs_per_year = TRADING_DAYS / rebalance
        stats["Ann. turnover"] = float(turnover.mean() * 2.0 * rebs_per_year)
    return stats


def _forward_returns(prices: pd.DataFrame, dates: pd.DatetimeIndex,
                     horizon: int) -> pd.DataFrame:
    """Return over the next ``horizon`` days, sampled on ``dates``."""
    fwd = prices.shift(-horizon) / prices - 1.0
    return fwd.reindex(dates)


def information_coefficient(prices: pd.DataFrame, signal: pd.DataFrame,
                            dates: pd.DatetimeIndex, horizon: int = 21) -> dict:
    """Rank IC: per-date Spearman corr between signal and forward return.

    Reports the IC time series plus its mean, t-stat and information ratio — the
    standard test of whether a signal *ranks* the cross-section at all.
    """
    fwd = _forward_returns(prices, dates, horizon)
    sig = signal.reindex(dates)
    ics = {}
    for d in dates:
        s, f = sig.loc[d], fwd.loc[d]
        pair = pd.concat([s, f], axis=1).dropna()
        if len(pair) >= 4:
            ics[d] = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
    ic = pd.Series(ics).dropna().sort_index()
    if ic.empty:
        return {"ic": ic, "mean_ic": np.nan, "t_stat": np.nan, "ic_ir": np.nan}
    t_stat = ic.mean() / (ic.std() / np.sqrt(len(ic))) if ic.std() > 0 else 0.0
    return {"ic": ic, "mean_ic": float(ic.mean()),
            "t_stat": float(t_stat),
            "ic_ir": float(ic.mean() / ic.std()) if ic.std() > 0 else 0.0}


def quantile_spread(prices: pd.DataFrame, signal: pd.DataFrame,
                    dates: pd.DatetimeIndex, n_quantiles: int = 5,
                    horizon: int = 21) -> pd.Series:
    """Mean annualized forward return per signal quantile (low → high).

    A monotone, upward-sloping bar chart is the visual proof a signal carries
    cross-sectional information; a flat or jagged one says it doesn't.
    """
    fwd = _forward_returns(prices, dates, horizon)
    sig = signal.reindex(dates)
    buckets = {q: [] for q in range(n_quantiles)}
    for d in dates:
        s, f = sig.loc[d].dropna(), fwd.loc[d]
        if len(s) < n_quantiles * 2:
            continue
        ranks = s.rank(method="first")
        q = ((ranks - 1) / len(s) * n_quantiles).astype(int).clip(0, n_quantiles - 1)
        for asset, qi in q.items():
            if asset in f and pd.notna(f[asset]):
                buckets[qi].append(f[asset])
    periods_per_year = TRADING_DAYS / horizon
    means = {f"Q{q + 1}": (np.mean(v) * periods_per_year if v else np.nan)
             for q, v in buckets.items()}
    return pd.Series(means)
