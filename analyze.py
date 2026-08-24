"""
Bitcoin data-science pipeline
==============================

Reads the raw daily OHLCV file (`bitcoin_dataset.csv`), cleans and validates it,
engineers a full set of technical / statistical features, computes headline
metrics an analyst actually reports (CAGR, annualised volatility, Sharpe, max
drawdown, return distribution moments, seasonality), and emits two artefacts:

  * data.js    -> `window.BTC_DATA = {...}`  (consumed by bitcoin_dashboard.html)
  * REPORT.md  -> a written summary of the findings

Design choices worth noting:
  * Bitcoin trades every calendar day, so the annualisation factor is 365, not
    252 (which is for equity trading days).
  * Volatility / Sharpe use *log* returns; headline "return" figures use simple
    returns because that is what a holder experiences.
  * RSI uses Wilder's smoothing (the canonical definition), not a plain SMA.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "bitcoin_dataset.csv"
TRADING_DAYS = 365          # BTC trades 24/7/365
RF_ANNUAL = 0.0             # risk-free rate assumption for Sharpe/Sortino


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def clean(x, nd=2):
    """Round a value for compact JSON, turning NaN/inf into None (-> JSON null)."""
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(xf):
        return None
    return round(xf, nd)


def col(series: pd.Series, nd=2):
    """Turn a pandas Series into a JSON-safe list with NaN -> None."""
    return [clean(v, nd) for v in series.to_numpy()]


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's exponential smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder's smoothing == EMA with alpha = 1/period
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


# --------------------------------------------------------------------------- #
# 1. Load & clean
# --------------------------------------------------------------------------- #
print("Loading", RAW.name)
df = pd.read_csv(RAW, parse_dates=["Date"])
df = df.rename(columns=str.lower)  # date, open, high, low, close, adj close, volume
df = df.sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)

n_raw = len(df)

# --- data-quality checks ---------------------------------------------------- #
issues = []

# OHLC integrity: high should be the max, low the min of the day's prices.
bad_hl = int((df["high"] < df["low"]).sum())
bad_hi = int((df["high"] < df[["open", "close"]].max(axis=1)).sum())
bad_lo = int((df["low"] > df[["open", "close"]].min(axis=1)).sum())
if bad_hl:
    issues.append(f"{bad_hl} rows where high < low")
if bad_hi:
    issues.append(f"{bad_hi} rows where high < max(open, close)")
if bad_lo:
    issues.append(f"{bad_lo} rows where low > min(open, close)")

# Non-positive prices / volumes
nonpos = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
if nonpos:
    issues.append(f"{nonpos} rows with a non-positive price")

# Calendar gaps (BTC trades daily, so any missing day is a data gap)
full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
missing_days = full_range.difference(df["date"])
if len(missing_days):
    issues.append(f"{len(missing_days)} missing calendar day(s)")

print(f"  rows={n_raw}  range={df['date'].min().date()} -> {df['date'].max().date()}")
print("  data-quality:", "; ".join(issues) if issues else "clean (no anomalies)")

# Work on an indexed copy for time-series ops
df = df.set_index("date")
close = df["close"]


# --------------------------------------------------------------------------- #
# 2. Feature engineering
# --------------------------------------------------------------------------- #
# Returns
df["ret"] = close.pct_change() * 100.0                 # simple daily return, %
df["logret"] = np.log(close / close.shift(1))          # log return (for stats)

# Moving averages
for w in (7, 20, 30, 50, 200):
    df[f"sma{w}"] = close.rolling(w).mean()

# Bollinger Bands (20, 2 sigma)
bb_std = close.rolling(20).std()
df["bb_up"] = df["sma20"] + 2 * bb_std
df["bb_low"] = df["sma20"] - 2 * bb_std

# EMAs + MACD (12, 26, 9)
ema12 = close.ewm(span=12, adjust=False).mean()
ema26 = close.ewm(span=26, adjust=False).mean()
df["macd"] = ema12 - ema26
df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
df["macd_hist"] = df["macd"] - df["macd_signal"]

# RSI (14)
df["rsi14"] = wilder_rsi(close, 14)

# Rolling annualised volatility (30d) from log returns, in %
df["vol30"] = df["logret"].rolling(30).std() * math.sqrt(TRADING_DAYS) * 100.0

# Cumulative growth of $1 invested on day 1
df["cum"] = close / close.iloc[0]

# Drawdown from the running all-time high, in %
running_max = close.cummax()
df["dd"] = (close / running_max - 1.0) * 100.0

# Descriptive long-term trend: OLS fit of log10(price) on time (days).
# This is a *descriptive* trend line, NOT a forecast.
t = np.arange(len(df), dtype=float)
logp = np.log10(close.to_numpy())
b, a = np.polyfit(t, logp, 1)              # slope, intercept
df["trend"] = np.power(10.0, a + b * t)


# --------------------------------------------------------------------------- #
# 3. Headline statistics
# --------------------------------------------------------------------------- #
logret = df["logret"].dropna()
ret = df["ret"].dropna()

first_close = float(close.iloc[0])
last_close = float(close.iloc[-1])
n_days = len(df)
years = (close.index[-1] - close.index[0]).days / 365.25

total_return = (last_close / first_close - 1.0) * 100.0
cagr = ((last_close / first_close) ** (1 / years) - 1.0) * 100.0
ann_vol = float(logret.std() * math.sqrt(TRADING_DAYS) * 100.0)
ann_mean = float(logret.mean() * TRADING_DAYS * 100.0)
sharpe = (ann_mean - RF_ANNUAL) / ann_vol if ann_vol else float("nan")

downside = logret[logret < 0]
downside_dev = float(downside.std() * math.sqrt(TRADING_DAYS) * 100.0)
sortino = (ann_mean - RF_ANNUAL) / downside_dev if downside_dev else float("nan")

ath = float(close.max())
ath_date = close.idxmax()
atl = float(close.min())
atl_date = close.idxmin()

max_dd = float(df["dd"].min())
max_dd_date = df["dd"].idxmin()

best_day = ret.idxmax()
worst_day = ret.idxmin()
pct_positive = float((ret > 0).mean() * 100.0)

current_dd = float(df["dd"].iloc[-1])
days_since_ath = int((close.index[-1] - ath_date).days)

stats = {
    "start": str(close.index[0].date()),
    "end": str(close.index[-1].date()),
    "n_days": n_days,
    "years": round(years, 2),
    "first_close": round(first_close, 2),
    "last_close": round(last_close, 2),
    "total_return_pct": round(total_return, 1),
    "cagr_pct": round(cagr, 1),
    "ann_vol_pct": round(ann_vol, 1),
    "sharpe": round(sharpe, 2),
    "sortino": round(sortino, 2),
    "ath": round(ath, 2),
    "ath_date": str(ath_date.date()),
    "atl": round(atl, 2),
    "atl_date": str(atl_date.date()),
    "max_dd_pct": round(max_dd, 1),
    "max_dd_date": str(max_dd_date.date()),
    "current_dd_pct": round(current_dd, 1),
    "days_since_ath": days_since_ath,
    "best_day": {"date": str(best_day.date()), "ret": round(float(ret.max()), 2)},
    "worst_day": {"date": str(worst_day.date()), "ret": round(float(ret.min()), 2)},
    "pct_positive_days": round(pct_positive, 1),
    "mean_daily_ret": round(float(ret.mean()), 3),
    "median_daily_ret": round(float(ret.median()), 3),
    "std_daily_ret": round(float(ret.std()), 3),
    "skew": round(float(ret.skew()), 3),
    "kurtosis": round(float(ret.kurtosis()), 3),  # excess kurtosis
    "multiple": round(last_close / first_close, 1),
}


# --------------------------------------------------------------------------- #
# 4. Aggregations for the dashboard
# --------------------------------------------------------------------------- #
# Calendar-year returns (year-end close vs previous year-end close; first year
# measured from the first available close).
yearly_close = close.resample("YE").last()
annual = []
prev = first_close
for ts, c in yearly_close.items():
    yr = ts.year
    year_open = close[close.index.year == yr].iloc[0]
    year_high = float(close[close.index.year == yr].max())
    year_low = float(close[close.index.year == yr].min())
    r = (c / prev - 1.0) * 100.0
    annual.append({
        "year": yr,
        "ret_pct": round(r, 1),
        "close": round(float(c), 2),
        "high": round(year_high, 2),
        "low": round(year_low, 2),
    })
    prev = c

# Monthly-return heatmap (year x month), % — using month-end closes.
monthly_close = close.resample("ME").last()
monthly_ret = monthly_close.pct_change() * 100.0
# seed the very first month's return from the intramonth move
first_month_mask = close.index <= monthly_close.index[0]
monthly_ret.iloc[0] = (monthly_close.iloc[0] / close[first_month_mask].iloc[0] - 1.0) * 100.0
years_list = sorted({ts.year for ts in monthly_ret.index})
heat = {y: [None] * 12 for y in years_list}
for ts, v in monthly_ret.items():
    heat[ts.year][ts.month - 1] = clean(v, 1)
heatmap = {"years": years_list, "matrix": [heat[y] for y in years_list]}

# Daily-return distribution (histogram) with a fitted normal overlay.
hist_counts, hist_edges = np.histogram(ret.to_numpy(), bins=61, range=(-30, 30))
centers = (hist_edges[:-1] + hist_edges[1:]) / 2
mu, sigma = float(ret.mean()), float(ret.std())
bin_w = hist_edges[1] - hist_edges[0]
normal_pdf = (1 / (sigma * math.sqrt(2 * math.pi))) * np.exp(-0.5 * ((centers - mu) / sigma) ** 2)
normal_counts = normal_pdf * len(ret) * bin_w
histogram = {
    "centers": [round(float(c), 2) for c in centers],
    "counts": [int(c) for c in hist_counts],
    "normal": [round(float(c), 1) for c in normal_counts],
    "mu": round(mu, 3),
    "sigma": round(sigma, 3),
}

# Bitcoin halving dates (block-reward halvings within the data window).
events = [
    {"date": "2016-07-09", "label": "2nd halving", "kind": "halving"},
    {"date": "2020-05-11", "label": "3rd halving", "kind": "halving"},
    {"date": "2024-04-20", "label": "4th halving", "kind": "halving"},
]
events = [e for e in events if stats["start"] <= e["date"] <= stats["end"]]


# --------------------------------------------------------------------------- #
# 5. Emit data.js
# --------------------------------------------------------------------------- #
dates = [d.strftime("%Y-%m-%d") for d in df.index]

payload = {
    "meta": {
        "generated_from": RAW.name,
        "quality": issues if issues else ["clean (no anomalies detected)"],
        "trading_days_per_year": TRADING_DAYS,
    },
    "stats": stats,
    "dates": dates,
    "open": col(df["open"], 2),
    "high": col(df["high"], 2),
    "low": col(df["low"], 2),
    "close": col(df["close"], 2),
    "volume": [None if pd.isna(v) else int(v) for v in df["volume"]],
    "sma7": col(df["sma7"], 2),
    "sma30": col(df["sma30"], 2),
    "sma50": col(df["sma50"], 2),
    "sma200": col(df["sma200"], 2),
    "bb_up": col(df["bb_up"], 2),
    "bb_mid": col(df["sma20"], 2),
    "bb_low": col(df["bb_low"], 2),
    "macd": col(df["macd"], 2),
    "macd_signal": col(df["macd_signal"], 2),
    "macd_hist": col(df["macd_hist"], 2),
    "rsi14": col(df["rsi14"], 1),
    "vol30": col(df["vol30"], 2),
    "ret": col(df["ret"], 3),
    "dd": col(df["dd"], 2),
    "cum": col(df["cum"], 3),
    "trend": col(df["trend"], 2),
    "annual": annual,
    "heatmap": heatmap,
    "histogram": histogram,
    "events": events,
}

data_js = HERE / "data.js"
with data_js.open("w", encoding="utf-8") as f:
    f.write("// Auto-generated by analyze.py — do not edit by hand.\n")
    f.write("window.BTC_DATA = ")
    json.dump(payload, f, separators=(",", ":"), allow_nan=False)
    f.write(";\n")
print(f"Wrote {data_js.name} ({data_js.stat().st_size/1024:.0f} KB)")


# --------------------------------------------------------------------------- #
# 6. Emit REPORT.md
# --------------------------------------------------------------------------- #
def money(x):
    return f"${x:,.0f}"


bull_years = [a for a in annual if a["ret_pct"] > 0]
bear_years = [a for a in annual if a["ret_pct"] <= 0]
best_year = max(annual, key=lambda a: a["ret_pct"])
worst_year = min(annual, key=lambda a: a["ret_pct"])

report = f"""# Bitcoin (BTC-USD) — Data Science Report

*Generated by `analyze.py` from `{RAW.name}`.*

## 1. Dataset

| | |
|---|---|
| Rows (trading days) | {n_days:,} |
| Date range | {stats['start']} → {stats['end']} ({stats['years']} years) |
| Data quality | {", ".join(payload['meta']['quality'])} |
| First close | {money(first_close)} |
| Last close | {money(last_close)} |

The file is daily OHLCV data. Bitcoin trades continuously, so every statistic
here annualises with **365** days (not the 252 trading days used for equities).

## 2. Headline performance

| Metric | Value |
|---|---|
| Total return (buy & hold) | **{total_return:,.0f}%**  ({stats['multiple']:,.0f}×) |
| CAGR | **{cagr:,.1f}%** per year |
| Annualised volatility | {ann_vol:,.1f}% |
| Sharpe ratio (rf=0) | {sharpe:.2f} |
| Sortino ratio (rf=0) | {sortino:.2f} |
| Max drawdown | **{max_dd:,.1f}%** (trough {stats['max_dd_date']}) |
| All-time high | {money(ath)} on {stats['ath_date']} |
| Current drawdown | {current_dd:,.1f}% ({days_since_ath} days since ATH) |

$1 invested on day one would be worth **{money(last_close/first_close)}** at the
end of the sample — but the ride included a peak-to-trough loss of
{abs(max_dd):.0f}%. High return, high pain: the two are inseparable in this asset.

## 3. Daily-return distribution

| Moment | Value |
|---|---|
| Mean daily return | {stats['mean_daily_ret']}% |
| Median daily return | {stats['median_daily_ret']}% |
| Std. dev (daily) | {stats['std_daily_ret']}% |
| Skewness | {stats['skew']} |
| Excess kurtosis | {stats['kurtosis']} |
| Positive days | {pct_positive:.1f}% |
| Best day | +{stats['best_day']['ret']}% on {stats['best_day']['date']} |
| Worst day | {stats['worst_day']['ret']}% on {stats['worst_day']['date']} |

The excess kurtosis of **{stats['kurtosis']}** (a normal distribution is 0)
confirms very **fat tails**: extreme days happen far more often than a bell curve
predicts. The dashboard overlays a fitted normal on the histogram to make this
visible — the real data is taller in the middle and heavier in the tails.

## 4. Returns by calendar year

Positive years: **{len(bull_years)}**  ·  Negative years: **{len(bear_years)}**
Best: **{best_year['year']} ({best_year['ret_pct']:+.0f}%)**  ·
Worst: **{worst_year['year']} ({worst_year['ret_pct']:+.0f}%)**

| Year | Return |
|---|---|
""" + "\n".join(f"| {a['year']} | {a['ret_pct']:+.1f}% |" for a in annual) + f"""

## 5. Method notes

* **Returns** — simple returns for headline figures (what a holder feels), log
  returns for volatility/Sharpe (additive, better-behaved statistically).
* **RSI(14)** — Wilder's exponential smoothing.
* **MACD** — EMA(12) − EMA(26), signal = EMA(9) of MACD.
* **Bollinger Bands** — SMA(20) ± 2σ.
* **Volatility** — 30-day rolling σ of log returns, annualised ×√365.
* **Trend line** — OLS fit of log₁₀(price) on time. This is **descriptive**
  (it summarises the long-run growth path); it is *not* a price forecast.

## 6. Artefacts

* `data.js` — all series + aggregates, consumed by the dashboard.
* `bitcoin_dashboard.html` — open in any browser (no server needed).
"""

report_md = HERE / "REPORT.md"
report_md.write_text(report, encoding="utf-8")
print(f"Wrote {report_md.name}")
print("Done.")
