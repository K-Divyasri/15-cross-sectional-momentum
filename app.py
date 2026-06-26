"""Streamlit UI for Cross-Sectional Momentum & Mean-Reversion.

    streamlit run app.py

Rank a universe each month, trade the top vs bottom decile, and see what survives
turnover and trading costs — with the IC, the quantile spread, and a cost-to-break-
even sweep that separates a real signal from a back-test artifact.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from xsmom.compare import available_signals, cost_sensitivity, run_all
from xsmom.data import DEFAULT_UNIVERSE, load_yfinance_panel, make_synthetic_panel

st.set_page_config(page_title="Cross-Sectional Momentum", page_icon="📊", layout="wide")
st.title("📊 Cross-Sectional Momentum & Mean-Reversion")
st.caption(
    "Rank the universe, go long the top decile and short the bottom, rebalance, and "
    "measure what's left after turnover and costs. Gross vs net is the whole story. "
    "Educational, not financial advice.")

with st.sidebar:
    st.header("Universe")
    source = st.radio("Source", ["Demo (synthetic)", "Yahoo Finance"], index=0)
    if source == "Yahoo Finance":
        tickers_raw = st.text_area(
            "Tickers (comma/space separated)", ", ".join(DEFAULT_UNIVERSE[:20]),
            height=80)
        period = st.selectbox("History", ["3y", "5y", "8y", "10y"], index=2)
    else:
        seed = st.number_input("Random seed", 0, 9999, 13)
        n_assets = st.slider("Assets", 10, 60, 30, step=5)
        n_days = st.slider("Days", 600, 2500, 1500, step=100)

    st.header("Strategy")
    chosen = st.multiselect("Signals", available_signals(), default=available_signals())
    n_quantiles = st.slider("Quantiles (deciles=10)", 3, 10, 5)
    rebalance = st.select_slider("Rebalance (days)", [5, 10, 21, 42, 63], value=21)
    cost_bps = st.slider("Trading cost (bps, one-way)", 0, 50, 10)
    long_short = st.checkbox("Long/short (else long-only)", value=True)

    run = st.button("▶ Run back-test", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False)
def _panel(source, **kw):
    if source == "Yahoo Finance":
        toks = [t.strip().upper() for t in kw["tickers"].replace(",", " ").split()]
        return load_yfinance_panel([t for t in toks if t], period=kw["period"])
    return make_synthetic_panel(n_assets=kw["n_assets"], n_days=kw["n_days"],
                                seed=kw["seed"])


if not run:
    st.info("Pick a universe and signals in the sidebar, then click **Run back-test**.")
    with st.expander("What you're looking at", expanded=True):
        st.markdown(
            "- **Momentum (12-1)** — trailing one-year return, skipping the last "
            "month. Buy past winners.\n"
            "- **Short-term reversal** — the *negative* of last month's return. "
            "Fade recent winners. (Watch its turnover.)\n"
            "- **Information coefficient (IC)** — does the signal *rank* next "
            "period's returns? A t-stat above ~2 is the bar.\n"
            "- **Quantile spread** — average forward return per bucket. A clean "
            "upward slope means the signal carries information.\n"
            "- **Cost sweep** — the bps level where net Sharpe hits zero. A signal "
            "that only works at 0 bps isn't tradable.")
    st.stop()

if not chosen:
    st.error("Select at least one signal.")
    st.stop()

try:
    if source == "Yahoo Finance":
        prices = _panel(source, tickers=tickers_raw, period=period)
    else:
        prices = _panel(source, n_assets=n_assets, n_days=n_days, seed=seed)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load data: {exc}")
    st.stop()

st.caption(f"Universe: **{prices.shape[1]} assets** · "
           f"{prices.index[0].date()} → {prices.index[-1].date()} "
           f"({len(prices)} trading days)")

with st.spinner("Ranking, trading, and costing every signal…"):
    out = run_all(prices, signals=chosen, n_quantiles=n_quantiles,
                  rebalance=rebalance, cost_bps=float(cost_bps), long_short=long_short)

board = out["leaderboard"]
runs = out["runs"]

# --------------------------------------------------------------------------- #
# Leaderboard
# --------------------------------------------------------------------------- #
st.subheader("🏆 Leaderboard")
st.caption("Sorted by **Net** Sharpe — gross is the brochure, net is the trade.")
show = board.copy()
for c in ["Gross Sharpe", "Net Sharpe", "Net CAGR", "Max DD", "Mean IC", "IC t-stat"]:
    show[c] = show[c].round(3)
show["Ann. turnover"] = show["Ann. turnover"].round(1)
st.dataframe(show, use_container_width=True)

best = board.index[0]
c1, c2, c3 = st.columns(3)
c1.metric("Best by Net Sharpe", best, f"{board.loc[best, 'Net Sharpe']:.2f}")
c2.metric("Its gross→net haircut",
          f"{board.loc[best, 'Gross Sharpe'] - board.loc[best, 'Net Sharpe']:.2f}")
c3.metric("Its IC t-stat", f"{board.loc[best, 'IC t-stat']:.2f}",
          help="Above ~2 ≈ the signal genuinely ranks the cross-section.")

# --------------------------------------------------------------------------- #
# Equity: gross vs net
# --------------------------------------------------------------------------- #
st.subheader("💹 Equity — gross vs net ($1 start)")
eq = go.Figure()
palette = ["#2E86DE", "#27AE60", "#E67E22", "#8E44AD", "#16A085"]
for i, (name, r) in enumerate(runs.items()):
    col = palette[i % len(palette)]
    bt = r["bt"]
    eq.add_trace(go.Scatter(x=bt.net_equity.index, y=bt.net_equity.values,
                            name=f"{name} — net", line=dict(color=col)))
    eq.add_trace(go.Scatter(x=bt.gross_equity.index, y=bt.gross_equity.values,
                            name=f"{name} — gross",
                            line=dict(color=col, dash="dot"), opacity=0.5))
eq.update_layout(height=420, yaxis_title="Equity (×)", legend=dict(orientation="h"))
st.plotly_chart(eq, use_container_width=True)

# --------------------------------------------------------------------------- #
# Per-signal diagnostics
# --------------------------------------------------------------------------- #
st.subheader("🔬 Signal diagnostics")
pick = st.selectbox("Signal", list(runs.keys()),
                    index=list(runs.keys()).index(best))
r = runs[pick]

d1, d2 = st.columns(2)
with d1:
    st.markdown("**Quantile spread** — annualized forward return per bucket")
    sp = r["quantile_spread"]
    bar = go.Figure(go.Bar(x=sp.index, y=sp.values * 100,
                           marker_color="#2E86DE"))
    bar.update_layout(height=320, yaxis_title="ann. return (%)",
                      xaxis_title="signal quantile (low → high)")
    st.plotly_chart(bar, use_container_width=True)
    st.caption("A clean upward slope = the signal ranks the cross-section.")

with d2:
    st.markdown("**Information coefficient** — rank corr, signal vs next-period return")
    ic = r["ic"]["ic"]
    icf = go.Figure()
    icf.add_trace(go.Scatter(x=ic.index, y=ic.values, mode="lines",
                             line=dict(color="#999", width=1), name="IC"))
    icf.add_trace(go.Scatter(x=ic.index, y=ic.rolling(12).mean().values,
                             mode="lines", line=dict(color="#2E86DE", width=2),
                             name="12-period mean"))
    icf.add_hline(y=0, line=dict(color="#444", width=1))
    icf.update_layout(height=320, yaxis_title="Spearman IC",
                      legend=dict(orientation="h"))
    st.plotly_chart(icf, use_container_width=True)
    st.caption(f"Mean IC {r['ic']['mean_ic']:+.3f} · t-stat "
               f"{r['ic']['t_stat']:+.2f} · IC IR {r['ic']['ic_ir']:+.2f}")

# --------------------------------------------------------------------------- #
# Cost sensitivity
# --------------------------------------------------------------------------- #
st.subheader("💸 Cost-to-break-even — " + pick)
st.caption(
    "Net Sharpe as trading costs rise. Where the line crosses zero is the most you "
    "can pay and still come out ahead. Reversal-type signals (high turnover) break "
    "even at far lower costs than momentum.")
cs = cost_sensitivity(prices, pick, n_quantiles=n_quantiles, rebalance=rebalance,
                      long_short=long_short)
csf = go.Figure(go.Scatter(x=cs.index, y=cs["Net Sharpe"].values, mode="lines+markers",
                           line=dict(color="#E67E22")))
csf.add_hline(y=0, line=dict(color="#444", width=1, dash="dash"))
csf.update_layout(height=320, xaxis_title="trading cost (bps, one-way)",
                  yaxis_title="Net Sharpe")
st.plotly_chart(csf, use_container_width=True)

st.divider()
st.caption(
    "Signals use past prices only; positions are held strictly forward (no "
    "lookahead). Costs are charged on traded notional at each rebalance. "
    "See ../proj_ideas.txt (#15) for the idea this implements.")
