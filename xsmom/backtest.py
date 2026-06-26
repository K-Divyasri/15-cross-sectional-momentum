"""The cross-sectional long/short back-test — vectorized, cost-aware, no lookahead.

At each rebalance the signal (known only from past prices) ranks the universe; we
go long the top names, short the bottom, hold to the next rebalance, and let the
book drift in between. Turnover is charged at every rebalance, so the **net** curve
is what you could actually trade — usually a good deal less exciting than gross.

Timing contract: the signal on day *d* is built from closes up to *d*; we trade at
*d*'s close, so the new book only earns from day *d+1* onward. No future leaks in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    gross_ret: pd.Series        # daily long/short return, before costs
    net_ret: pd.Series          # daily return after trading costs
    gross_equity: pd.Series
    net_equity: pd.Series
    turnover: pd.Series         # one-way fraction of book traded, per rebalance
    rebalance_dates: pd.DatetimeIndex
    n_long: int
    n_short: int


def _target_weights(sig_row: pd.Series, n_quantiles: int,
                    long_short: bool) -> pd.Series:
    """Dollar-neutral target: long side sums to +1, short side to -1 (gross 2)."""
    s = sig_row.dropna()
    w = pd.Series(0.0, index=sig_row.index)
    if len(s) < 4:
        return w
    k = max(1, int(round(len(s) / n_quantiles)))
    order = s.sort_values()
    longs = order.index[-k:]
    w[longs] = 1.0 / len(longs)
    if long_short:
        shorts = order.index[:k]
        w[shorts] = -1.0 / len(shorts)
    return w


def run_backtest(prices: pd.DataFrame, signal: pd.DataFrame,
                 n_quantiles: int = 5, rebalance: int = 21,
                 cost_bps: float = 10.0, long_short: bool = True) -> BacktestResult:
    """Run the panel back-test for one signal.

    cost_bps is charged one-way on traded notional at each rebalance.
    """
    rets = prices.pct_change().reindex(columns=signal.columns)
    valid = signal.dropna(how="all")
    if valid.empty:
        raise ValueError("Signal is empty after warmup — need more history.")

    first = valid.index[0]
    days = prices.index[prices.index >= first]
    rebal_dates = days[::rebalance]

    assets = signal.columns
    w_prev = pd.Series(0.0, index=assets)     # book held into the current day
    gross, net, turn = {}, {}, {}
    n_long = n_short = 0

    rebal_set = set(rebal_dates)
    for d in days:
        r = rets.loc[d].reindex(assets).fillna(0.0)
        gross[d] = float((w_prev * r).sum())

        # Drift the book with today's moves before any rebalance.
        w = w_prev * (1.0 + r)

        cost = 0.0
        if d in rebal_set:
            target = _target_weights(signal.loc[d], n_quantiles, long_short)
            traded = float((target - w).abs().sum())
            cost = traded * cost_bps / 1e4
            turn[d] = 0.5 * traded
            w = target
            n_long = int((target > 0).sum())
            n_short = int((target < 0).sum())

        net[d] = gross[d] - cost
        w_prev = w

    gret = pd.Series(gross).sort_index()
    nret = pd.Series(net).sort_index()
    return BacktestResult(
        gross_ret=gret, net_ret=nret,
        gross_equity=(1.0 + gret).cumprod(),
        net_equity=(1.0 + nret).cumprod(),
        turnover=pd.Series(turn).sort_index(),
        rebalance_dates=pd.DatetimeIndex(rebal_dates),
        n_long=n_long, n_short=n_short)
