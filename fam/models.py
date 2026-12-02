"""Stage 1: predict taxi-out, airborne and taxi-in times."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT = ["Origin", "Dest", "ac"]
NUM = ["distance", "seats", "load_factor", "headwind_kt", "temp_cruise_k",
       "o_tmpf", "o_sknt", "o_gust", "o_vsby", "o_ceil", "o_precip", "o_thunder",
       "d_tmpf", "d_sknt", "d_gust", "d_vsby", "d_ceil", "d_precip", "d_thunder",
       "orig_deps_hr", "dest_arrs_hr", "dep_hour_local", "dow", "month", "holiday", "near_holiday"]
FEATURES = CAT + NUM
NAMES = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
         "rf": "Random forest", "mlp": "MLP", "linear": "Linear regression"}


def _as_cat(X: pd.DataFrame, cats: dict | None = None) -> pd.DataFrame:
    X = X[FEATURES].copy()
    for c in CAT:
        X[c] = pd.Categorical(X[c], categories=None if cats is None else cats[c])
    return X


class Model:
    """A thin wrapper so every learner takes the same DataFrame."""

    def __init__(self, kind: str, rs: int = 42, quantile: float | None = None, n_jobs: int = -1):
        self.kind, self.rs, self.q, self.n_jobs = kind, rs, quantile, n_jobs

    def fit(self, X: pd.DataFrame, y):
        self.cats = {c: sorted(X[c].dropna().unique()) for c in CAT}
        k = self.kind
        if k == "lightgbm":
            import lightgbm as lgb
            obj = {"objective": "quantile", "alpha": self.q} if self.q else {}
            self.m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63,
                                       min_child_samples=40, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, random_state=self.rs, verbose=-1,
                                       n_jobs=self.n_jobs, **obj)
            self.m.fit(_as_cat(X, self.cats), y)
        elif k == "xgboost":
            import xgboost as xgb
            self.m = xgb.XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=8,
                                      subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                      enable_categorical=True, random_state=self.rs, n_jobs=self.n_jobs)
            self.m.fit(_as_cat(X, self.cats), y)
        elif k == "catboost":
            from catboost import CatBoostRegressor
            self.m = CatBoostRegressor(iterations=500, learning_rate=0.1, depth=8, verbose=0,
                                       random_seed=self.rs, thread_count=self.n_jobs, allow_writing_files=False)
            Xc = X[FEATURES].copy()
            Xc[CAT] = Xc[CAT].astype(str)
            self.m.fit(Xc, y, cat_features=CAT)
        else:
            pre = ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM)])
            est = {"rf": RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_samples=0.3,
                                               n_jobs=self.n_jobs, random_state=self.rs),
                   "mlp": MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=200,
                                       random_state=self.rs),
                   "linear": LinearRegression()}[k]
            self.m = make_pipeline(pre, est)
            self.m.fit(X[FEATURES], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind in ("lightgbm", "xgboost"):
            return self.m.predict(_as_cat(X, self.cats))
        if self.kind == "catboost":
            Xc = X[FEATURES].copy()
            Xc[CAT] = Xc[CAT].astype(str)
            return self.m.predict(Xc)
        return self.m.predict(X[FEATURES])


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {"R2": r2_score(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "MAE": mean_absolute_error(y, p), "MAPE": float(np.mean(np.abs((y - p) / np.maximum(y, 1))) * 100)}


def rolling_folds(df: pd.DataFrame, cfg: dict):
    """Train on everything before month m, test on month m, for the validation months."""
    P = cfg["periods"]
    d = pd.to_datetime(df.FlightDate)
    months = pd.period_range(pd.Timestamp(P["train_end"]) + pd.Timedelta(days=1), P["valid_end"], freq="M")
    months = months[-cfg["ml"]["n_rolling_folds"]:]
    for m in months:
        tr = (d >= pd.Timestamp(P["train_start"])) & (d < m.start_time)
        te = (d >= m.start_time) & (d <= m.end_time)
        yield str(m), df.index[tr], df.index[te]


def evaluate_models(df: pd.DataFrame, cfg: dict, kinds=None) -> pd.DataFrame:
    kinds = kinds or list(NAMES)
    rows = []
    for target in cfg["ml"]["targets"]:
        for kind in kinds:
            fold_rows = []
            for name, tr, te in rolling_folds(df, cfg):
                m = Model(kind, cfg["ml"]["random_state"]).fit(df.loc[tr], df.loc[tr, target])
                fold_rows.append(metrics(df.loc[te, target], m.predict(df.loc[te])))
            r = pd.DataFrame(fold_rows).mean().to_dict()
            rows.append({"target": target, "model": NAMES[kind], "kind": kind, **r})
            print(f"  {target:9s} {NAMES[kind]:18s} R2={r['R2']:.3f} RMSE={r['RMSE']:.2f}", flush=True)
    return pd.DataFrame(rows)


def fit_final(df: pd.DataFrame, cfg: dict, table1: pd.DataFrame, model_dir: Path) -> dict:
    """Refit the best model per target on all data up to the end of validation, plus quantile models."""
    P = cfg["periods"]
    d = pd.to_datetime(df.FlightDate)
    data = df[(d >= pd.Timestamp(P["train_start"])) & (d <= pd.Timestamp(P["valid_end"]))]
    model_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for target in cfg["ml"]["targets"]:
        best = table1[table1.target == target].sort_values("RMSE").iloc[0]["kind"]
        out[(target, 0.5)] = Model(best, cfg["ml"]["random_state"]).fit(data, data[target])
        for q in cfg["ml"]["quantiles"]:
            out[(target, q)] = Model("lightgbm", cfg["ml"]["random_state"], quantile=q).fit(data, data[target])
        print(f"  final {target}: {NAMES[best]}", flush=True)
    joblib.dump(out, model_dir / "stage1_models.joblib")
    return out


def shap_figures(df: pd.DataFrame, cfg: dict, fig_dir: Path, target="air_time", n=5000):
    """SHAP summary and headwind dependence by aircraft type, from a LightGBM model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    fig_dir.mkdir(parents=True, exist_ok=True)
    P = cfg["periods"]
    d = pd.to_datetime(df.FlightDate)
    data = df[(d >= pd.Timestamp(P["train_start"])) & (d <= pd.Timestamp(P["valid_end"]))]
    m = Model("lightgbm", cfg["ml"]["random_state"]).fit(data, data[target])
    X = _as_cat(data.sample(min(n, len(data)), random_state=0), m.cats)
    sv = shap.TreeExplainer(m.m).shap_values(X)
    plt.figure()
    shap.summary_plot(sv, X, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(fig_dir / f"fig1_shap_summary_{target}.png", dpi=200)
    plt.close("all")

    j = list(X.columns).index("headwind_kt")
    fig, ax = plt.subplots(figsize=(6, 4))
    for ac, g in X.groupby("ac", observed=True):
        idx = X.index.get_indexer(g.index)
        ax.scatter(g.headwind_kt, sv[idx, j], s=4, alpha=0.4, label=ac)
    ax.set_xlabel("Mean headwind along route (kt)")
    ax.set_ylabel(f"SHAP value for {target} (min)")
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"fig1b_headwind_by_type_{target}.png", dpi=200)
    plt.close(fig)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)
    return imp
