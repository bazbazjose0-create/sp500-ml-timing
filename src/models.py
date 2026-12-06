"""Forecasting models and the expanding-window (walk-forward) engine.

Every model exposes ``fit_predict(X_train, y_train, X_test) -> np.ndarray``.
Hyper-parameters are chosen INSIDE each training window: the last
``VAL_MONTHS`` observations of the window are a pseudo-out-of-sample
validation block (time-ordered, never shuffled). The model is then refit on
the full window with the selected hyper-parameters. Nothing after the
forecast origin is ever used.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
VAL_MONTHS = 120
SEED = 42


def _mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def _split(X, y):
    return X[:-VAL_MONTHS], y[:-VAL_MONTHS], X[-VAL_MONTHS:], y[-VAL_MONTHS:]


# ----------------------------------------------------------------- benchmarks
class HistoricalAverage:
    name = "HA"

    def fit_predict(self, X, y, Xt):
        return np.full(len(Xt), y.mean())


class KitchenSinkOLS:
    name = "OLS"

    def fit_predict(self, X, y, Xt):
        return LinearRegression().fit(X, y).predict(Xt)


class CombinationForecast:
    """Rapach, Strauss & Zhou (2010): equal-weight mean of univariate OLS forecasts.

    The headline method in Rapach & Zhou (2020)."""
    name = "Combination"

    def fit_predict(self, X, y, Xt):
        preds = [LinearRegression().fit(X[:, [j]], y).predict(Xt[:, [j]]) for j in range(X.shape[1])]
        return np.mean(preds, axis=0)


# ----------------------------------------------------------------- ML models
class ElasticNetModel:
    name = "ElasticNet"
    grid = [(a, l1) for a in np.logspace(-5, -1.5, 8) for l1 in (0.1, 0.5, 0.9)]

    def _fit(self, X, y, a, l1):
        sc = StandardScaler().fit(X)
        m = ElasticNet(alpha=a, l1_ratio=l1, max_iter=20000).fit(sc.transform(X), y)
        return sc, m

    def fit_predict(self, X, y, Xt):
        Xa, ya, Xv, yv = _split(X, y)
        scores = []
        for a, l1 in self.grid:
            sc, m = self._fit(Xa, ya, a, l1)
            scores.append(_mse(yv, m.predict(sc.transform(Xv))))
        self.best_ = self.grid[int(np.argmin(scores))]
        self.scaler_, self.model_ = self._fit(X, y, *self.best_)
        return self.model_.predict(self.scaler_.transform(Xt))


class RandomForestModel:
    name = "RandomForest"
    grid = [(d, f) for d in (2, 3, 5) for f in (0.33, 0.67)]

    def _fit(self, X, y, d, f):
        return RandomForestRegressor(n_estimators=300, max_depth=d, max_features=f,
                                     min_samples_leaf=10, n_jobs=-1, random_state=SEED).fit(X, y)

    def fit_predict(self, X, y, Xt):
        Xa, ya, Xv, yv = _split(X, y)
        scores = [_mse(yv, self._fit(Xa, ya, d, f).predict(Xv)) for d, f in self.grid]
        self.best_ = self.grid[int(np.argmin(scores))]
        self.model_ = self._fit(X, y, *self.best_)
        return self.model_.predict(Xt)


class GradientBoostingModel:
    """LightGBM with shallow trees, strong shrinkage; number of trees chosen on validation."""
    name = "GBM"
    n_grid = (50, 100, 200, 400, 800)

    def _params(self):
        return dict(objective="regression", learning_rate=0.01, num_leaves=4, max_depth=2,
                    min_child_samples=20, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=2)

    def fit_predict(self, X, y, Xt):
        Xa, ya, Xv, yv = _split(X, y)
        m = lgb.LGBMRegressor(n_estimators=max(self.n_grid), **self._params()).fit(Xa, ya)
        scores = [_mse(yv, m.predict(Xv, num_iteration=n)) for n in self.n_grid]
        self.best_ = self.n_grid[int(np.argmin(scores))]
        self.model_ = lgb.LGBMRegressor(n_estimators=self.best_, **self._params()).fit(X, y)
        return self.model_.predict(Xt)


class NeuralNetModel:
    """Small feed-forward net (Gu, Kelly & Xiu 2020 'NN2'-style), averaged over seeds."""
    name = "NeuralNet"
    grid = (1e-3, 1e-2, 1e-1)
    seeds = (0, 1, 2, 3, 4)

    def _fit(self, X, y, alpha, seed):
        return MLPRegressor(hidden_layer_sizes=(16, 8), activation="relu", alpha=alpha,
                            learning_rate_init=1e-3, max_iter=300, early_stopping=True,
                            validation_fraction=0.15, n_iter_no_change=20,
                            random_state=seed).fit(X, y)

    def _ens(self, X, y, Xt, alpha):
        sx = StandardScaler().fit(X)
        mu, sd = y.mean(), y.std()
        preds = [self._fit(sx.transform(X), (y - mu) / sd, alpha, s).predict(sx.transform(Xt))
                 for s in self.seeds]
        return mu + sd * np.mean(preds, axis=0)

    def fit_predict(self, X, y, Xt):
        Xa, ya, Xv, yv = _split(X, y)
        scores = [_mse(yv, self._ens(Xa, ya, Xv, a)) for a in self.grid]
        self.best_ = self.grid[int(np.argmin(scores))]
        return self._ens(X, y, Xt, self.best_)


MODELS = [HistoricalAverage, KitchenSinkOLS, CombinationForecast,
          ElasticNetModel, RandomForestModel, GradientBoostingModel, NeuralNetModel]
ML_MODELS = ["ElasticNet", "RandomForest", "GBM", "NeuralNet"]


# ----------------------------------------------------------------- walk-forward
def walk_forward(data: pd.DataFrame, features: list[str], oos_start: str = "1965-01",
                 refit_every: int = 12, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window out-of-sample forecasts.

    Forecast origin t is the row whose target is month t+1. ``oos_start`` is the
    first TARGET month. At an origin t only rows s <= t-1 are used for training
    (their targets, month s+1 <= t, are already realised). Models are refit every
    ``refit_every`` months; between refits the latest fitted model is reused.
    Returns (forecasts, chosen hyper-parameters per refit).
    """
    first_origin = pd.Timestamp(oos_start) - pd.offsets.MonthBegin(1)
    origins = data.index[data.index >= first_origin]
    X_all = data[features].to_numpy()
    y_all = data["y"].to_numpy()
    preds = {m.name: np.full(len(origins), np.nan) for m in MODELS}
    hp_log = []

    blocks = [origins[i:i + refit_every] for i in range(0, len(origins), refit_every)]
    for block in blocks:
        t0 = data.index.get_loc(block[0])
        X_tr, y_tr = X_all[:t0], y_all[:t0]           # rows s <= t0-1
        idx = [data.index.get_loc(t) for t in block]
        X_te = X_all[idx]
        pos = [origins.get_loc(t) for t in block]
        rec = {"refit_origin": block[0], "n_train": t0}
        for M in MODELS:
            m = M()
            preds[M.name][pos] = m.fit_predict(X_tr, y_tr, X_te)
            if hasattr(m, "best_"):
                rec[M.name] = m.best_
        hp_log.append(rec)
        if verbose:
            print(f"refit {block[0]:%Y-%m}  n_train={t0}", flush=True)

    fc = pd.DataFrame(preds, index=origins)
    fc["Ensemble"] = fc[ML_MODELS].mean(axis=1)
    fc.insert(0, "y", data.loc[origins, "y"])
    fc.insert(1, "rf", data.loc[origins, "rf"])
    return fc, pd.DataFrame(hp_log)
