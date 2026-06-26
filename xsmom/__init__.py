"""
Cross-Sectional Momentum & Mean-Reversion.

Rank a universe each month, go long the top decile and short the bottom, hold,
rebalance — then measure what's actually left after **turnover and trading costs**.
The point isn't to find a magic signal; it's to size the gap between the gross
back-test everyone shows and the net result you could really trade.

Public API
----------
    from xsmom.data import make_synthetic_panel, load_yfinance_panel
    from xsmom.compare import run_all, run_strategy
"""

from .compare import run_all, run_strategy

__all__ = ["run_all", "run_strategy"]
__version__ = "0.1.0"
