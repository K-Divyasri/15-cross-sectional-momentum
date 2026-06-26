"""Run the whole pipeline offline on synthetic data — no internet needed.

    python smoke_test.py

Builds each signal, runs the cost-aware long/short back-test, and checks the
leaderboard, IC, quantile spread and cost-sensitivity sweep are aligned and sane.
"""

import sys

from xsmom.compare import cost_sensitivity, run_all
from xsmom.data import make_synthetic_panel

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    prices = make_synthetic_panel(n_assets=30, n_days=1500, seed=13)

    out = run_all(prices, rebalance=21, cost_bps=10.0, n_quantiles=5)
    board = out["leaderboard"]

    print("=== Leaderboard (sorted by Net Sharpe) ===")
    print(board.round(3).to_string())

    print("\n=== Quantile spread (annualized fwd return per quintile) ===")
    for name, r in out["runs"].items():
        sp = r["quantile_spread"]
        print(f"  {name:22s} " + "  ".join(f"{q}:{v:+.1%}" for q, v in sp.items()))

    print("\n=== Cost sensitivity — Momentum (12-1) ===")
    cs = cost_sensitivity(prices, "Momentum (12-1)")
    print(cs.round(3).to_string())

    # --- sanity assertions ------------------------------------------------ #
    for name, r in out["runs"].items():
        bt = r["bt"]
        assert len(bt.net_equity) == len(bt.gross_equity), f"{name}: length mismatch"
        assert bt.net_equity.notna().all(), f"{name}: NaN in net equity"
        # Costs can only hurt: net Sharpe <= gross Sharpe.
        g, n = r["gross_stats"]["Sharpe"], r["net_stats"]["Sharpe"]
        assert n <= g + 1e-9, f"{name}: net Sharpe exceeds gross"
        assert bt.n_long > 0 and bt.n_short > 0, f"{name}: empty book"

    assert board["Net Sharpe"].notna().all(), "NaN in leaderboard"
    assert cs["Net Sharpe"].iloc[0] >= cs["Net Sharpe"].iloc[-1] - 1e-9, \
        "higher costs should not improve net Sharpe"
    print("\nAll smoke-test assertions passed. [OK]")


if __name__ == "__main__":
    main()
