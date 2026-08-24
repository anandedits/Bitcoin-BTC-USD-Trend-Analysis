# ₿ Bitcoin (BTC-USD) — Data Science Project & Interactive Dashboard

An end-to-end analysis of **4,280 daily observations** of Bitcoin
(**2014-09-17 → 2026-06-05**, ~11.7 years), from raw OHLCV data to a polished,
**offline interactive dashboard** you open with a double-click.

![overview](https://img.shields.io/badge/rows-4%2C280-blue) ![span](https://img.shields.io/badge/span-11.7%20years-blue) ![deps-none](https://img.shields.io/badge/runtime%20deps-none-brightgreen)

---

## Quick start

**Just want the dashboard?** Double-click **`bitcoin_dashboard.html`** — it opens in
any browser, no server or internet needed. (It loads `data.js` from the same folder.)

**Want to re-run the analysis** (e.g. after updating `bitcoin_dataset.csv`):

```bash
python analyze.py
```

That regenerates `data.js` and `REPORT.md`. Requires `pandas` + `numpy` only.

---

## What's in the box

| File | Role |
|---|---|
| `bitcoin_dataset.csv` | Raw input — daily Open/High/Low/Close/Adj Close/Volume |
| `analyze.py` | **The pipeline** — clean → validate → engineer features → compute stats → export |
| `data.js` | Generated: all series, indicators & aggregates (`window.BTC_DATA`) |
| `bitcoin_dashboard.html` | **The dashboard** — self-contained, interactive, light/dark |
| `REPORT.md` | Written findings & method notes |
| `README.md` | This file |

---

## The data-science workflow

Thinking like a data scientist, the project moves through the standard stages:

1. **Load & validate.** Parse dates, sort, de-duplicate. Run integrity checks:
   OHLC ordering (`high ≥ low`, `high ≥ max(open,close)`, …), non-positive prices,
   and **calendar-gap detection** (Bitcoin trades every day, so any missing date is
   a real gap). Result: **clean — no anomalies, no gaps.**
2. **Feature engineering.** Simple & log returns, SMA(7/20/30/50/200), EMA(12/26),
   **MACD(12,26,9)**, **RSI(14)** (Wilder), **Bollinger Bands(20, 2σ)**, 30-day
   annualised **rolling volatility**, cumulative growth of \$1, and **drawdown** from
   the running all-time high.
3. **Statistics.** CAGR, annualised volatility, **Sharpe & Sortino** (rf = 0),
   max drawdown, return-distribution moments (skew, **excess kurtosis**), positive-day
   rate, best/worst days.
4. **Aggregation.** Calendar-year returns, a **month × year seasonality matrix**, and
   a return **histogram with a fitted normal overlay**.
5. **Delivery.** Everything exported to `data.js` and rendered in the dashboard, which
   **recomputes every statistic against whatever date range you select.**

> **Annualisation uses 365 days**, not the 252 trading days used for equities —
> Bitcoin never closes.

---

## Headline findings

| Metric | Value |
|---|---|
| Total return (buy & hold) | **+13,221%** (≈ 133×) |
| CAGR | **51.8% / yr** |
| Annualised volatility | 67% |
| Sharpe / Sortino (rf=0) | 0.62 / 0.77 |
| Max drawdown | **−83%** (trough 2018-12-15) |
| All-time high | **$124,753** (2025-10-06) |
| Worst day | **−37%** (2020-03-12, COVID crash) |
| Excess kurtosis of daily returns | **7.9** → very fat tails |

**The story in one line:** extraordinary long-run growth bought with brutal
volatility — an 83% peak-to-trough loss along the way, daily returns far fatter-tailed
than a bell curve, and roughly one losing calendar year in three. See `REPORT.md`
for the full write-up.

---

## Dashboard features

- **Overview** — price with toggleable overlays (MA 7/30/50/200, Bollinger Bands,
  descriptive log-trend), **log/linear** scale, a shared **volume** sub-panel, plus
  drawdown and growth-of-\$1 charts. Halving dates (⟠) are marked.
- **Returns & Risk** — return-by-year bars, the daily-return **histogram vs a fitted
  normal**, and a **monthly seasonality heatmap**.
- **Volatility & Momentum** — rolling volatility, RSI with 30/70 bands, MACD.
- **Data** — the full table (accessible twin of every chart) + one-click CSV export
  of all engineered features.
- **Interaction** — a date-range filter (All / 10Y / 5Y / 2Y / 1Y / 6M / 3M / YTD)
  that **rescopes every chart and KPI**, crosshair tooltips on every time series, and
  a **light/dark theme** toggle.

### Design notes
Charts follow a disciplined visualization system: a single y-axis per panel (volume
is a *separate* panel, never a misleading dual-axis overlay), a colorblind-validated
categorical palette, blue↔red diverging encoding for gains/losses, hairline gridlines,
legends for every multi-series chart, and a table view so no value is locked behind a
hover. Both light and dark themes are purpose-built, not auto-inverted.

---

## Caveats

- The **log-trend line** is a *descriptive* OLS fit of log₁₀(price) on time — it
  summarises the historical growth path and is **not a price forecast**.
- Past performance says nothing about the future; this is analysis of history, not
  investment advice.
