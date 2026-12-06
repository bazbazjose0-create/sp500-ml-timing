"""Generates capstone.ipynb (kept as a script so the notebook is diff-able)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Does machine learning time the S&P 500 better than the historical average?
**AI for Finance – Capstone (Type B: replication + extension)** · José ("Pepe") · IE University, Dec 2026

Replicates the forecast-combination result of **Rapach & Zhou (2020)** and extends it with the machine-learning
models of **Gu, Kelly & Xiu (2020)** on monthly S&P 500 data, out-of-sample 1965-01 to 2026-10.
Running this notebook top to bottom reproduces every table and figure in the manuscript (≈4 minutes on Colab CPU)."""),
md("## 0. Setup\nIn Colab, the first cell clones the repository and installs the pinned dependencies. Locally, run from the repo root."),
code("""import os, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO = "https://github.com/<your-github-user>/sp500-ml-timing.git"   # <- edit after uploading
    if not os.path.exists("sp500-ml-timing"):
        !git clone -q $REPO
    %cd sp500-ml-timing
    !pip -q install -r requirements.txt
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
print(os.getcwd())"""),
code("""import numpy as np, pandas as pd
from IPython.display import Image, display
from src.data import build_dataset, FEATURES, recession_indicator
from src.models import walk_forward
from src.evaluation import evaluate, rolling_var, buy_and_hold
from src.report import build_all
pd.set_option("display.width", 200); pd.set_option("display.precision", 3)
np.random.seed(42)
REFRESH = False   # True = re-download Shiller + FRED (numbers will move slightly with data revisions)"""),
md("""## 1. Data and real-time predictors
Sources: Shiller S&P 500 file (price, dividends, earnings, CPI, 10-year yield, CAPE), FRED (3-month T-bill, Moody's AAA/BAA),
French 1-month T-bill before April 1953. Row *t* is a forecast origin; the target is the excess return of month *t+1*.

**Look-ahead safeguards:** prices and rates enter with a one-month lag, dividends/earnings/CAPE with three months, CPI with two.
Shiller prices are monthly *averages*, which manufacture a lag-1 autocorrelation in returns (Working, 1960) – the diagnostic below shows it
(≈0.23) and shows that our skip-month momentum feature carries none of it."""),
code("""data = build_dataset(refresh=REFRESH)
print(f"{len(data)} monthly origins: {data.index[0]:%Y-%m} -> {data.index[-1]:%Y-%m}")
print("Lag-1/2/3 autocorrelation of raw monthly returns:", [round(data['ret'].autocorr(k), 3) for k in (1, 2, 3)])
print("corr(mom1 feature, target):", round(np.corrcoef(data['mom1'], data['y'])[0, 1], 4))
data[["y"] + FEATURES].describe().T[["mean", "std", "min", "max"]]"""),
md("""## 2. Expanding-window forecasts
Models: historical average (HA, benchmark), kitchen-sink OLS, forecast combination (Rapach-Strauss-Zhou), elastic net,
random forest, LightGBM, a 2-layer neural net (5-seed average) and an equal-weight ML ensemble. Each January the models are refit on
all data available at that date; hyper-parameters are picked on the last 120 months of that window only (time-ordered validation)."""),
code("""fc, hp = walk_forward(data, FEATURES, oos_start="1965-01", verbose=False)
fc.to_csv("results/forecasts.csv"); hp.to_csv("results/tables/hyperparameters.csv", index=False)
print(fc.shape); hp.tail()"""),
md("## 3. Tables and figures\nBuilds Tables 1–7 (CSV in `results/tables`) and Figures 1–6 (PNG in `results/figures`)."),
code("""T = build_all(data, fc)
T["table2_main"].round(3)"""),
md("**Table 3 – sub-samples** (new context = 2010–2026)"),
code("""T["table3_subsamples"].pivot(index="model", columns="sample", values="R2_OS_%").round(2)"""),
code("""T["table3_subsamples"].pivot(index="model", columns="sample", values="cer_gain_bps").round(0)"""),
md("**Table 4 – robustness** · **Table 5 – error analysis**"),
code("""T["table4_robustness"].pivot(index="model", columns="spec", values="cer_gain_bps").round(0)"""),
code("""T["table5_error_analysis"].round(3)"""),
md("**Interpretability** – elastic-net coefficients (bp per 1 s.d.) at each decade, and SHAP for the GBM."),
code("""T["enet_coefs"].round(1)"""),
code("""for f in ["fig1_cumulative_dsse", "fig2_wealth", "fig3_weights", "fig4_subsamples", "fig5_shap", "fig6_shap_dependence"]:
    display(Image(f"results/figures/{f}.png", width=760))"""),
md("""## 4. Take-aways
1. **Replication holds:** forecast combination beats the historical average out-of-sample (positive R²_OS, Clark-West p ≈ 0.01), with gains concentrated in 1965–1994 and in recessions.
2. **ML extension does not:** every ML model has a negative R²_OS. Their forecasts are 6–9× more volatile than the combination's, and almost all of their error is variance, not bias – the signature of fitting noise.
3. **Economic angle:** tree models cut the maximum drawdown (≈ −49% vs −64%) and earn large utility gains in recessions, but lose more in expansions; only with higher risk aversion (γ = 5) do RF/GBM add value.
4. **New context (2010–2026):** no model reliably beats the historical average; the elastic net shrinks every predictor to zero after 2004."""),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/capstone.ipynb")
print("written")
