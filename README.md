# 📊 Cross-Sectional Momentum & Mean-Reversion

Most momentum tutorials stop at the gross back-test — the pretty equity curve that
ignores what it costs to trade. This project ranks a whole universe each month,
goes **long the top decile and short the bottom**, holds, rebalances, and then does
the part that actually matters: **measures what survives turnover and trading
costs**, and whether the signal *ranks* the cross-section at all.

> ⚠️ **Educational project, not financial advice.**

---

## The honest result, up front

- **Momentum (12-1)** ranks winners reasonably but its edge is thin — on realistic
  data the IC t-stat sits near the significance line, not comfortably past it.
- **Short-term reversal** often looks *better gross* — and then ~40%/yr turnover
  hands most of it back in costs.
- The **cost-to-break-even sweep** is the headline: a signal that only works at
  0 bps isn't a strategy. Showing exactly where net Sharpe crosses zero is the
  difference between a back-test and a trade.

Gross is the brochure; net is the trade. The whole app is built to show the gap.

---

## What's measured

| Diagnostic | Question it answers |
|---|---|
| **Gross vs net Sharpe** | How much does turnover cost you? |
| **Information coefficient** (rank IC + t-stat) | Does the signal *rank* next period's returns? |
| **Quantile spread** | Are forward returns monotone in the signal? |
| **Annualized turnover** | How much book do you churn? |
| **Cost-to-break-even** | The most you can pay per trade and still profit. |

---

## How it stays honest

- **No lookahead.** A signal on day *d* uses closes up to *d*; the book it sets is
  traded at *d*'s close and only earns from *d+1* on.
- **Costs are real.** One-way basis-point cost charged on traded notional at every
  rebalance; the book drifts between rebalances rather than magically resetting.
- **Apples to apples.** Every signal gets the same universe, schedule, cost and
  metrics, so "momentum beats reversal" is a fair claim.
- **Ranking ≠ profit.** IC and the quantile spread test whether the signal *ranks*;
  Sharpe-after-costs tests whether trading it *pays*. They're reported separately.

---

## Project structure

```
15-cross-sectional-momentum/
├── app.py                # Streamlit UI: leaderboard, gross/net equity, IC, spread, cost sweep
├── smoke_test.py         # offline end-to-end check (synthetic universe)
├── requirements.txt
└── xsmom/
    ├── data.py           # synthetic panel + yfinance multi-asset loader
    ├── signals.py        # momentum, short-term reversal, z-score blend
    ├── backtest.py       # quantile long/short book, drift, turnover, costs
    ├── metrics.py        # Sharpe/Sortino/DD, rank IC, quantile spread
    └── compare.py        # run signals side by side + cost-sensitivity sweep
```

---

## Run it locally

```bash
cd 15-cross-sectional-momentum

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt

python smoke_test.py            # offline sanity check
streamlit run app.py            # UI at http://localhost:8501
```

Leave the source on **Demo (synthetic)** for a guaranteed first run, then switch to
**Yahoo Finance** and paste your own universe of tickers.

---

## Use it from code

```python
from xsmom.data import make_synthetic_panel, load_yfinance_panel
from xsmom.compare import run_all, cost_sensitivity

prices = make_synthetic_panel(seed=13)        # or load_yfinance_panel(period="8y")
out = run_all(prices, rebalance=21, cost_bps=10)

print(out["leaderboard"])                      # gross/net Sharpe, turnover, IC
print(cost_sensitivity(prices, "Momentum (12-1)"))   # net Sharpe vs cost
```

---

## Deploy (free, no card)

- **Streamlit Community Cloud** — point it at `15-cross-sectional-momentum/app.py`
  (copy `requirements.txt` to the repo root if you deploy the whole folder).
- **Hugging Face Spaces** (Streamlit SDK) — same idea.
- **Docker** (`Dockerfile` included) — reads `$PORT`, works on Render/Railway/Fly.

No paid APIs: synthetic data works offline, real data comes from Yahoo Finance.

---

## Relationship to the rest of the repo

This is idea **#15** in `../proj_ideas.txt`. It shares the no-lookahead, cost-aware,
anti-overfit philosophy of **#08 backtesting framework** and **#11 algo zoo**, and
complements **#01 pairs trading** (a *time-series* stat-arb) with a *cross-sectional*
one.

## Honest limitations

- Equal-weight deciles; no risk model, sector or beta neutralization (natural v2).
- Costs are a flat bps assumption — no market-impact or borrow-cost modeling for the
  short leg.
- Turnover counts at rebalance, not intra-period drift trades.
- Past performance doesn't predict the future.

## License
MIT — do whatever you like, no warranty.
