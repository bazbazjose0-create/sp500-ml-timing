# Can Machine Learning Time the S&P 500?

**AI for Finance capstone, Type B (replication and extension).** Prof. Josep Gisbert, IE University, December 2026.

This project replicates the forecast-combination result of **Rapach & Zhou (2020)** (course list #34) and
extends it with the machine-learning models of **Gu, Kelly & Xiu (2020)** (course list #21). The task is to
predict the monthly S&P 500 equity premium in real time and turn the forecasts into an equity/T-bill allocation.
All forecasts are out-of-sample, from January 1965 to October 2026 (742 months), using expanding windows.

| Model | R²_OS vs historical average | Clark-West p | CER gain (bp/yr, γ=3, 10bp costs) | Max drawdown |
|---|---|---|---|---|
| Historical average | – | – | 0 | −63.5% |
| **Combination** | **+0.48%** | **0.013** | +1 | −63.4% |
| Elastic net | −1.74% | 0.98 | −128 | −59.7% |
| Random forest | −2.69% | 0.30 | −56 | −50.6% |
| Gradient boosting | −1.86% | 0.39 | −44 | −48.8% |
| Neural network | −2.56% | 0.38 | −112 | −70.5% |
| ML ensemble | −1.25% | 0.47 | −110 | −68.5% |

## Run it

**Google Colab:** upload this folder to GitHub. Open `notebooks/capstone.ipynb` in Colab, set `REPO` in the
first cell to your repository URL, then use *Runtime → Run all*. It takes about 4 minutes on CPU.

**Locally (Python ≥ 3.10):**
```bash
pip install -r requirements.txt
python run_all.py              # full pipeline: data -> walk-forward -> tables -> figures
python run_all.py --reuse      # rebuild tables/figures from the cached results/forecasts.csv
python run_all.py --refresh    # re-download Shiller + FRED first (numbers move slightly with data revisions)
```
Seeds are fixed. Re-running reproduces `results/forecasts.csv` to within 1e-16.

## Repository layout
```
data/                    snapshots used for the paper (exact reproducibility)
  shiller_sp500.csv      Shiller S&P 500 monthly data (github.com/datasets/s-and-p-500)
  fred_rates.csv         FRED TB3MS, AAA, BAA, 1934-01 to 2026-11
  ff_rf.csv              Kenneth French 1-month T-bill return (via the `arch` package), used before 1953-04
src/
  data.py                target + 13 real-time predictors, publication lags, NBER recession dates
  models.py              HA, OLS, combination, elastic net, random forest, LightGBM, neural net; walk-forward engine
  evaluation.py          R²_OS, Clark-West test, mean-variance weights, CER, Sharpe, drawdown, turnover, costs
  report.py              all tables (results/tables) and figures (results/figures)
notebooks/capstone.ipynb end-to-end notebook (executed; outputs saved)
notebooks/make_notebook.py  script that generates the notebook
run_all.py               command-line entry point
```

## Manuscript → code map
| Manuscript | File | Function |
|---|---|---|
| Table 1 (main results) | results/tables/table2_main.csv | `evaluation.evaluate` |
| Table 2 (sub-samples) | results/tables/table3_subsamples.csv | `report.tables` |
| Table 3 (robustness), sign restriction | results/tables/table4_robustness.csv | `report.tables` |
| Section 3.3 error analysis | results/tables/table5_error_analysis.csv | `report.tables` |
| Section 3.4 interpretability | table6_enet_coefficients_bp.csv, table7_shap.csv | `report.interpretability` |
| Figures 1–6 | results/figures/ | `report.figures`, `report.interpretability` |
| Section 2.2 autocorrelation diagnostic | table1b_return_autocorr.csv | `data.build_dataset` |

## Key design choices (look-ahead safeguards)
- **Timing:** row *t* is a forecast origin; the target is the excess return of month *t+1*. Training at origin *t* uses only rows whose targets are already realised.
- **Publication lags:** prices and rates enter at *t−1*, dividends/earnings/CAPE at *t−3*, and CPI inflation at *t−2*.
- **Averaged prices:** Shiller prices are monthly averages, which creates a lag-1 return autocorrelation of 0.23 (Working, 1960). The one-month skip removes it: corr(mom1, target) = −0.002.
- **Tuning:** hyper-parameters are chosen on the last 120 months of each training window, in time order. Refits happen each January.

## Use of generative AI
This project was built with Claude (Anthropic) as a coding and writing assistant. The manuscript gives the details.
