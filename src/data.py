"""Data pipeline: S&P 500 excess returns and real-time predictors.

Sources (snapshots in ``data/``; ``refresh=True`` re-downloads them):
  * Shiller S&P 500 monthly data (price, dividends, earnings, CPI, 10y yield, CAPE)
    https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv
  * FRED: TB3MS (3m T-bill), AAA and BAA Moody's corporate yields
    https://fred.stlouisfed.org/graph/fredgraph.csv?id=TB3MS,AAA,BAA
  * Kenneth French 1-month T-bill return (RF), 1926-2018, shipped with the
    ``arch`` package; used only before TB3MS starts (April 1953).

Timing convention (the key look-ahead safeguard)
-----------------------------------------------
Row ``t`` is a forecast origin at the end of month t.
  * Target ``y_t`` = S&P 500 excess return realised during month t+1.
  * Features ``X_t`` use only information dated t-1 or earlier:
      - prices, rates and spreads: month t-1 (one-month implementation lag).
        Shiller prices are monthly AVERAGES of daily closes, which mechanically
        create first-order autocorrelation in returns (Working, 1960). Skipping
        one month removes that artefact from every price-based feature.
      - dividends, earnings, CAPE: month t-3 (publication lag of S&P reports).
      - inflation: CPI change from t-3 to t-2 (CPI is released mid next month).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

SHILLER_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=TB3MS,AAA,BAA&cosd=1934-01-01"

FEATURES = [
    "dp",      # log dividend-price ratio
    "ep",      # log earnings-price ratio
    "de",      # log dividend payout ratio
    "cape",    # log Shiller CAPE (PE10)
    "tbl",     # 3-month T-bill rate (annual %)
    "lty",     # 10-year Treasury yield (annual %)
    "tms",     # term spread lty - tbl
    "dfy",     # default spread BAA - AAA
    "infl",    # monthly CPI inflation (%)
    "mom1",    # 1-month return (skip-month)
    "mom12",   # 12-month return (skip-month)
    "ma12",    # price relative to its 12-month moving average (technical signal)
    "rvol12",  # 12-month realised volatility of monthly returns
]


def _load_raw(refresh: bool = False):
    if refresh:
        shiller = pd.read_csv(SHILLER_URL)
        fred = pd.read_csv(FRED_URL).rename(columns={"observation_date": "date"})
        shiller.to_csv(DATA_DIR / "shiller_sp500.csv", index=False)
        fred.to_csv(DATA_DIR / "fred_rates.csv", index=False)
    shiller = pd.read_csv(DATA_DIR / "shiller_sp500.csv", parse_dates=["Date"]).set_index("Date")
    fred = pd.read_csv(DATA_DIR / "fred_rates.csv", parse_dates=["date"]).set_index("date")
    ff = pd.read_csv(DATA_DIR / "ff_rf.csv", parse_dates=["date"]).set_index("date")
    for df in (shiller, fred, ff):
        df.index = df.index.to_period("M").to_timestamp()
    return shiller, fred.apply(pd.to_numeric, errors="coerce"), ff


def build_dataset(refresh: bool = False, last_target: str = "2026-10") -> pd.DataFrame:
    """Return a monthly DataFrame indexed by forecast origin t with FEATURES, y, rf."""
    shiller, fred, ff = _load_raw(refresh)
    df = shiller.rename(columns={
        "SP500": "P", "Dividend": "D", "Earnings": "E",
        "Consumer Price Index": "CPI", "Long Interest Rate": "LTY", "PE10": "PE10",
    })[["P", "D", "E", "CPI", "LTY", "PE10"]].copy()
    df = df.join(fred, how="left").join(ff, how="left")

    # Total return during month t+1 (dividends paid at D/12 per month). The last
    # few months of D are not yet published by Shiller: carry the last value
    # forward ONLY for the realised-return target (never for features).
    d_target = df["D"].ffill()
    ret_next = (df["P"].shift(-1) + d_target.shift(-1) / 12) / df["P"] - 1

    # Risk-free return over month t+1: TB3MS known at t; French RF before 1953-04.
    rf_tb = df["TB3MS"] / 1200
    rf_ff = df["RF"].shift(-1) / 100
    rf_next = rf_tb.where(rf_tb.notna(), rf_ff)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret_next
    out["rf"] = rf_next
    out["y"] = ret_next - rf_next

    P1 = df["P"].shift(1)                                  # price at t-1
    D3, E3 = df["D"].shift(3), df["E"].shift(3)            # publication lag
    out["dp"] = np.log(D3) - np.log(P1)
    out["ep"] = np.log(E3) - np.log(P1)
    out["de"] = np.log(D3) - np.log(E3)
    out["cape"] = np.log(df["PE10"].shift(3))
    tbl = df["TB3MS"].where(df["TB3MS"].notna(), df["RF"] * 12)
    out["tbl"] = tbl.shift(1)
    out["lty"] = df["LTY"].shift(1)
    out["tms"] = out["lty"] - out["tbl"]
    out["dfy"] = (df["BAA"] - df["AAA"]).shift(1)
    out["infl"] = 100 * np.log(df["CPI"]).diff().shift(2)
    r_m = df["P"].pct_change()                              # price return month t
    out["mom1"] = r_m.shift(1)
    out["mom12"] = df["P"].shift(1) / df["P"].shift(13) - 1
    out["ma12"] = P1 / df["P"].rolling(12).mean().shift(1) - 1
    out["rvol12"] = r_m.shift(1).rolling(12).std() * np.sqrt(12)

    out = out.loc[:pd.Timestamp(last_target) - pd.offsets.MonthBegin(1)]
    out = out.dropna(subset=FEATURES + ["y"])
    return out


# NBER recession months (month after peak through trough), from nber.org/cycles.
NBER_PEAK_TROUGH = [
    ("1937-05", "1938-06"), ("1945-02", "1945-10"), ("1948-11", "1949-10"),
    ("1953-07", "1954-05"), ("1957-08", "1958-04"), ("1960-04", "1961-02"),
    ("1969-12", "1970-11"), ("1973-11", "1975-03"), ("1980-01", "1980-07"),
    ("1981-07", "1982-11"), ("1990-07", "1991-03"), ("2001-03", "2001-11"),
    ("2007-12", "2009-06"), ("2020-02", "2020-04"),
]


def recession_indicator(index: pd.DatetimeIndex) -> pd.Series:
    """1 if the TARGET month (t+1) is an NBER recession month."""
    target = index + pd.offsets.MonthBegin(1)
    flag = np.zeros(len(index), dtype=int)
    for peak, trough in NBER_PEAK_TROUGH:
        lo = pd.Timestamp(peak) + pd.offsets.MonthBegin(1)
        hi = pd.Timestamp(trough)
        flag |= ((target >= lo) & (target <= hi)).astype(int)
    return pd.Series(flag, index=index, name="recession")
