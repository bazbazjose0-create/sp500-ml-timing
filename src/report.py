"""Builds every table and figure used in the manuscript from the cached forecasts."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .data import FEATURES, recession_indicator
from .evaluation import buy_and_hold, cumulative_dsse, evaluate, portfolio, rolling_var
from .models import ElasticNetModel, GradientBoostingModel

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
MODELS = ["OLS", "Combination", "ElasticNet", "RandomForest", "GBM", "NeuralNet", "Ensemble"]

# Validated categorical palette (fixed order) + neutral inks.
C = {"Combination": "#257de0", "RandomForest": "#f47230", "GBM": "#00b894",
     "HA": "#191919", "BuyHold": "#9c9c9c", "Ensemble": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.titleweight": "bold",
    "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False,
    "lines.linewidth": 1.6, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _shade_recessions(ax, index):
    rec = recession_indicator(index)
    tgt = index + pd.offsets.MonthBegin(1)
    on = None
    for d, r in zip(tgt, rec):
        if r and on is None:
            on = d
        if not r and on is not None:
            ax.axvspan(on, d, color="#ececec", lw=0, zorder=0)
            on = None


def tables(data: pd.DataFrame, fc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    var = rolling_var(data["y"])
    out = {}
    desc = data[["y"] + FEATURES].describe().T[["mean", "std", "min", "max"]]
    desc["AR(1)"] = [data[c].autocorr(1) for c in desc.index]
    out["table1_descriptives"] = desc
    # Data diagnostic: Shiller averaged prices -> spurious lag-1 autocorrelation.
    raw_ret = data["ret"]
    out["table1b_return_autocorr"] = pd.DataFrame(
        {"lag": [1, 2, 3], "autocorr": [raw_ret.autocorr(k) for k in (1, 2, 3)],
         "corr(feature mom1, target)": [np.corrcoef(data["mom1"], data["y"])[0, 1], np.nan, np.nan]})
    main = evaluate(fc, MODELS, var=var, gamma=3, tc_bps=10)
    bh = pd.DataFrame([buy_and_hold(fc)], index=["Buy&Hold"])
    out["table2_main"] = pd.concat([main, bh])

    rec = recession_indicator(fc.index)
    subs = {"1965-1994": fc.index < "1995", "1995-2026": fc.index >= "1995",
            "2010-2026 (new context)": fc.index >= "2009-12",
            "2020-2026 (COVID, rate shock, AI boom)": fc.index >= "2019-12",
            "NBER recessions": rec == 1, "NBER expansions": rec == 0}
    rows = []
    for name, mask in subs.items():
        e = evaluate(fc, MODELS, var=var, mask=mask)
        for m in MODELS:
            rows.append({"sample": name, "model": m, "R2_OS_%": e.loc[m, "R2_OS_%"],
                         "CW_p": e.loc[m, "CW_p"], "cer_gain_bps": e.loc[m, "cer_gain_bps"],
                         "n_months": int(mask.sum())})
    out["table3_subsamples"] = pd.DataFrame(rows)

    spec = {"Baseline (gamma=3, 10bp)": dict(),
            "Sign restriction (forecast>=0)": dict(restrict=True),
            "Risk aversion gamma=5": dict(gamma=5),
            "Costs 50bp": dict(tc_bps=50),
            "No costs": dict(tc_bps=0)}
    rows = []
    for name, kw in spec.items():
        e = evaluate(fc, MODELS, var=var, **{"gamma": 3, "tc_bps": 10, **kw})
        for m in MODELS:
            rows.append({"spec": name, "model": m, "R2_OS_%": e.loc[m, "R2_OS_%"],
                         "CW_p": e.loc[m, "CW_p"], "sharpe": e.loc[m, "sharpe"],
                         "cer_gain_bps": e.loc[m, "cer_gain_bps"]})
    out["table4_robustness"] = pd.DataFrame(rows)

    # Error analysis: MSPE = bias^2 + variance of the error.
    rows = []
    for m in ["HA"] + MODELS:
        e = fc["y"] - fc[m]
        rows.append({"model": m, "mean_forecast_%": 100 * fc[m].mean(),
                     "forecast_sd_%": 100 * fc[m].std(),
                     "corr_with_y": np.corrcoef(fc[m], fc["y"])[0, 1],
                     "MSPE_x1e4": 1e4 * np.mean(e ** 2),
                     "bias_sq_x1e4": 1e4 * e.mean() ** 2,
                     "err_var_x1e4": 1e4 * e.var(ddof=0)})
    out["table5_error_analysis"] = pd.DataFrame(rows).set_index("model")

    for k, v in out.items():
        v.to_csv(TAB / f"{k}.csv")
    return out


def figures(data: pd.DataFrame, fc: pd.DataFrame) -> None:
    var = rolling_var(data["y"])
    idx = fc.index + pd.offsets.MonthBegin(1)   # plot against the target month

    # Fig 1 - cumulative difference in squared errors (Goyal-Welch)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    _shade_recessions(ax, fc.index)
    for m in ["Combination", "RandomForest", "GBM"]:
        s = 1e2 * cumulative_dsse(fc, m)
        ax.plot(idx, s, color=C[m], label=m)
        ax.annotate(m, (idx[-1], s.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title("Fig. 1  Cumulative SSE(HA) - SSE(model), x100")
    ax.set_ylabel("Above 0 = beats historical average")
    ax.legend(loc="lower left", ncol=3)
    ax.text(0.99, 0.98, "Grey bands: NBER recessions", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color=INK2)
    fig.savefig(FIG / "fig1_cumulative_dsse.png"); plt.close(fig)

    # Fig 2 - wealth of $1, net of 10bp costs, log scale
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    _shade_recessions(ax, fc.index)
    series = {"HA": portfolio(fc, "HA", var)["rp"],
              "Combination": portfolio(fc, "Combination", var)["rp"],
              "GBM": portfolio(fc, "GBM", var)["rp"],
              "BuyHold": fc["rf"] + fc["y"]}
    labels = {"HA": "Historical average", "Combination": "Combination",
              "GBM": "GBM", "BuyHold": "Buy & hold S&P 500"}
    for k, rp in series.items():
        w = (1 + rp).cumprod()
        ax.plot(idx, w, color=C[k], label=labels[k], lw=1.4 if k != "BuyHold" else 1.2)
    ax.set_yscale("log")
    ax.set_title("Fig. 2  Growth of $1, mean-variance investor (gamma = 3), net of 10 bp costs")
    ax.set_ylabel("Wealth (log scale)")
    ax.legend(loc="upper left", ncol=2)
    fig.savefig(FIG / "fig2_wealth.png"); plt.close(fig)

    # Fig 3 - equity weight over time
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    _shade_recessions(ax, fc.index)
    for m in ["HA", "GBM"]:
        ax.plot(idx, portfolio(fc, m, var)["w"], color=C[m],
                label="Historical average" if m == "HA" else m, lw=1.2)
    ax.set_ylim(-0.05, 1.6)
    ax.set_title("Fig. 3  Equity weight chosen by the strategy (bounded 0 to 1.5)")
    ax.legend(loc="lower left", ncol=2)
    fig.savefig(FIG / "fig3_weights.png"); plt.close(fig)

    # Fig 4 - R2_OS by sub-sample (Combination vs GBM vs Ensemble)
    t3 = pd.read_csv(TAB / "table3_subsamples.csv")
    samples = ["1965-1994", "1995-2026", "2010-2026 (new context)",
               "NBER recessions", "NBER expansions"]
    ms = ["Combination", "GBM", "Ensemble"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(len(samples)); bw = 0.26
    for i, m in enumerate(ms):
        v = [t3[(t3["sample"] == s) & (t3["model"] == m)]["R2_OS_%"].iloc[0] for s in samples]
        ax.bar(x + (i - 1) * bw, v, width=bw - 0.03, color=C[m], label=m)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, ["1965-1994", "1995-2026", "2010-2026\n(new context)",
                      "NBER\nrecessions", "NBER\nexpansions"])
    ax.set_ylabel("R2_OS vs historical average (%)")
    ax.set_title("Fig. 4  Out-of-sample R2 by sub-sample")
    ax.legend(ncol=3, loc="lower left")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "fig4_subsamples.png"); plt.close(fig)


def interpretability(data: pd.DataFrame) -> pd.DataFrame:
    """SHAP for the GBM fitted on the full sample available at the last origin, and
    elastic-net standardised coefficients over expanding windows."""
    X, y = data[FEATURES].to_numpy(), data["y"].to_numpy()
    gbm = GradientBoostingModel()
    gbm.fit_predict(X[:-1], y[:-1], X[-1:])
    sv = shap.TreeExplainer(gbm.model_).shap_values(X[:-1])
    imp = pd.Series(np.abs(sv).mean(axis=0) * 1e4, index=FEATURES).sort_values()

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.barh(imp.index, imp.values, color="#257de0", height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=7.5, color=INK)
    ax.set_xlabel("Mean |SHAP| (basis points of monthly excess return)")
    ax.set_title("Fig. 5  GBM feature importance (SHAP), full sample")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "fig5_shap.png"); plt.close(fig)

    # Partial dependence of the top-3 drivers via SHAP dependence
    top = imp.index[::-1][:3]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, f in zip(axes, top):
        j = FEATURES.index(f)
        ax.scatter(X[:-1, j], sv[:, j] * 1e4, s=4, color="#257de0", alpha=0.5, lw=0)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xlabel(f)
    axes[0].set_ylabel("SHAP (bp)")
    fig.suptitle("Fig. 6  How the top GBM drivers move the forecast", x=0.02, ha="left",
                 fontweight="bold", fontsize=10)
    fig.savefig(FIG / "fig6_shap_dependence.png"); plt.close(fig)

    rows = []
    for end in pd.date_range("1964-12-01", data.index[-1], freq="10YS-DEC"):
        t0 = data.index.get_loc(data.index[data.index >= end][0])
        en = ElasticNetModel()
        en.fit_predict(X[:t0], y[:t0], X[t0:t0 + 1])
        rows.append(pd.Series(en.model_.coef_ * 1e4, index=FEATURES, name=f"{end:%Y}"))
    coefs = pd.DataFrame(rows)
    coefs.to_csv(TAB / "table6_enet_coefficients_bp.csv")
    imp.sort_values(ascending=False).rename("mean_abs_shap_bp").to_csv(TAB / "table7_shap.csv")
    return coefs


def build_all(data: pd.DataFrame, fc: pd.DataFrame):
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    t = tables(data, fc)
    figures(data, fc)
    t["enet_coefs"] = interpretability(data)
    return t
