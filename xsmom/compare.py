"""Run signals through the same back-test and line them up fairly.

This is the entry point the UI and smoke test call. Every signal gets the same
universe, the same rebalance schedule, the same cost assumption and the same
metrics — so "momentum beats reversal" is an apples-to-apples claim.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .metrics import information_coefficient, perf_stats, quantile_spread
from .signals import SIGNALS, build_signal


def run_strategy(prices: pd.DataFrame, signal_name: str, n_quantiles: int = 5,
                 rebalance: int = 21, cost_bps: float = 10.0,
                 long_short: bool = True) -> dict:
    """Back-test one signal and bundle its curves, stats and diagnostics."""
    sig = build_signal(signal_name, prices)
    bt = run_backtest(prices, sig, n_quantiles=n_quantiles, rebalance=rebalance,
                      cost_bps=cost_bps, long_short=long_short)

    gross_stats = perf_stats(bt.gross_ret, rebalance=rebalance)
    net_stats = perf_stats(bt.net_ret, turnover=bt.turnover, rebalance=rebalance)
    ic = information_coefficient(prices, sig, bt.rebalance_dates, horizon=rebalance)
    spread = quantile_spread(prices, sig, bt.rebalance_dates,
                             n_quantiles=n_quantiles, horizon=rebalance)

    return {"name": signal_name, "bt": bt, "signal": sig,
            "gross_stats": gross_stats, "net_stats": net_stats,
            "ic": ic, "quantile_spread": spread}


def run_all(prices: pd.DataFrame, signals: list[str] | None = None,
            n_quantiles: int = 5, rebalance: int = 21, cost_bps: float = 10.0,
            long_short: bool = True) -> dict:
    """Back-test several signals and assemble a net-Sharpe leaderboard."""
    names = signals or list(SIGNALS)
    runs = {n: run_strategy(prices, n, n_quantiles, rebalance, cost_bps, long_short)
            for n in names}

    rows = []
    for n, r in runs.items():
        rows.append({
            "Signal": n,
            "Gross Sharpe": r["gross_stats"].get("Sharpe", np.nan),
            "Net Sharpe": r["net_stats"].get("Sharpe", np.nan),
            "Net CAGR": r["net_stats"].get("CAGR", np.nan),
            "Max DD": r["net_stats"].get("Max drawdown", np.nan),
            "Ann. turnover": r["net_stats"].get("Ann. turnover", np.nan),
            "Mean IC": r["ic"].get("mean_ic", np.nan),
            "IC t-stat": r["ic"].get("t_stat", np.nan),
        })
    board = pd.DataFrame(rows).set_index("Signal").sort_values(
        "Net Sharpe", ascending=False)
    return {"runs": runs, "leaderboard": board}


def cost_sensitivity(prices: pd.DataFrame, signal_name: str,
                     cost_grid: list[float] | None = None, n_quantiles: int = 5,
                     rebalance: int = 21, long_short: bool = True) -> pd.DataFrame:
    """Net Sharpe of one signal across a sweep of trading-cost assumptions.

    The break-even cost — where net Sharpe crosses zero — is the honest headline:
    a signal that only works at 0 bps isn't a strategy.
    """
    grid = cost_grid or [0, 2, 5, 10, 20, 30, 50]
    sig = build_signal(signal_name, prices)
    out = {}
    for c in grid:
        bt = run_backtest(prices, sig, n_quantiles=n_quantiles,
                          rebalance=rebalance, cost_bps=c, long_short=long_short)
        out[c] = perf_stats(bt.net_ret, rebalance=rebalance).get("Sharpe", np.nan)
    return pd.Series(out, name="Net Sharpe").rename_axis("Cost (bps)").to_frame()


def available_signals() -> list[str]:
    return list(SIGNALS)
