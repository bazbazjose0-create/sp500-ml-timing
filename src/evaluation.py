"""Statistical and economic evaluation of out-of-sample equity-premium forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ------------------------------------------------------------- statistical
def r2_oos(y, f, bench):
    """Campbell & Thompson (2008) out-of-sample R^2 relative to the benchmark (%)."""
    return 100 * (1 - np.sum((y - f) ** 2) / np.sum((y - bench) ** 2))


def clark_west(y, f, bench):
    """Clark & West (2007) MSPE-adjusted test, H1: model beats the nested benchmark.
    Returns (t-stat, one-sided p-value)."""
    adj = (y - bench) ** 2 - ((y - f) ** 2 - (bench - f) ** 2)
    t = adj.mean() / (adj.std(ddof=1) / np.sqrt(len(adj)))
    return float(t), float(1 - stats.norm.cdf(t))


# ------------------------------------------------------------- economic
def weights(f, var, gamma=3.0, lo=0.0, hi=1.5):
    """Mean-variance weight on the S&P 500: w = f / (gamma * sigma^2), bounded.
    lo=0 forbids shorting, hi=1.5 allows at most 50% leverage (Campbell-Thompson 2008)."""
    return np.clip(f / (gamma * var), lo, hi)


def rolling_var(y: pd.Series, window=60):
    """Variance of excess returns realised up to the origin (no look-ahead): at origin t,
    the latest realised excess return is y_{t-1} (the return of month t)."""
    return y.shift(1).rolling(window, min_periods=window).var()


def portfolio(fc: pd.DataFrame, model: str, var: pd.Series, gamma=3.0, tc_bps=0.0,
              restrict=False) -> pd.DataFrame:
    f = fc[model].clip(lower=0) if restrict else fc[model]
    w = weights(f, var.loc[fc.index], gamma)
    turnover = w.diff().abs().fillna(w.iloc[0])
    rp_gross = fc["rf"] + w * fc["y"]
    rp = rp_gross - tc_bps / 1e4 * turnover
    return pd.DataFrame({"w": w, "turnover": turnover, "rp": rp, "rp_gross": rp_gross})


def perf_stats(rp: pd.Series, rf: pd.Series, gamma=3.0) -> dict:
    ex = rp - rf
    wealth = (1 + rp).cumprod()
    dd = wealth / wealth.cummax() - 1
    return {
        "ann_return_%": 100 * ((1 + rp).prod() ** (12 / len(rp)) - 1),
        "ann_vol_%": 100 * rp.std() * np.sqrt(12),
        "sharpe": ex.mean() / ex.std() * np.sqrt(12),
        "cer_%": 100 * 12 * (rp.mean() - gamma / 2 * rp.var()),
        "max_drawdown_%": 100 * dd.min(),
    }


def evaluate(fc: pd.DataFrame, models: list[str], gamma=3.0, tc_bps=10.0,
             restrict=False, var=None, mask=None) -> pd.DataFrame:
    """One row per model: R2_OS, Clark-West p, and portfolio metrics net of costs.
    ``mask`` selects a sub-sample of origins for robustness tables."""
    var = rolling_var(fc["y"]) if var is None else var
    rows = []
    for m in ["HA"] + models:
        p = portfolio(fc, m, var, gamma, tc_bps, restrict)
        sub = fc if mask is None else fc[mask]
        p = p.loc[sub.index]
        f = sub[m].clip(lower=0) if restrict else sub[m]
        row = {"model": m}
        if m != "HA":
            row["R2_OS_%"] = r2_oos(sub["y"], f, sub["HA"])
            row["CW_t"], row["CW_p"] = clark_west(sub["y"], f, sub["HA"])
        row.update(perf_stats(p["rp"], sub["rf"], gamma))
        row["avg_weight"] = p["w"].mean()
        row["turnover_%/mo"] = 100 * p["turnover"].mean()
        rows.append(row)
    out = pd.DataFrame(rows).set_index("model")
    out.insert(out.columns.get_loc("cer_%") + 1, "cer_gain_bps",
               100 * (out["cer_%"] - out.loc["HA", "cer_%"]))
    return out


def buy_and_hold(fc: pd.DataFrame, gamma=3.0) -> dict:
    rp = fc["rf"] + fc["y"]
    return perf_stats(rp, fc["rf"], gamma)


def cumulative_dsse(fc: pd.DataFrame, model: str) -> pd.Series:
    """Goyal & Welch (2008) cumulative difference in squared errors: HA minus model.
    Rising = model is out-performing the historical average."""
    return ((fc["y"] - fc["HA"]) ** 2 - (fc["y"] - fc[model]) ** 2).cumsum()
