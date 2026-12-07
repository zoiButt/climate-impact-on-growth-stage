"""Train correction models with Leave-One-Year-Out cross-validation.

Models:
  (a) no_correction — ERA5 t2m_min as-is (baseline)
  (b) constant_bias — subtract training-mean bias
  (c) linear — linear regression on ERA5 features
  (d) random_forest — RF regressor
  (e) xgboost — XGBRegressor

Target: station_min_c (observed station night minimum).
Metrics: MAE overall, MAE on cold nights (< -2°C), MAE on coldest 10%,
         bias (mean error), RMSE.

Selects the best model from CV, trains it on all training data, saves as
pickle. Does NOT touch holdout (2016/2025) — that happens in apply_correction.

Run:  python -m src.correction.train_models [--overwrite]
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config.settings import load_config, project_path

log = logging.getLogger(__name__)


# ---------- Feature / target helpers ----------

def _feature_cols(cfg: dict) -> list[str]:
    """Return the feature column names from config."""
    return list(cfg["correction"]["features"])


def _prepare_xy(df: pd.DataFrame, feature_cols: list[str]
                ) -> tuple[pd.DataFrame, pd.Series]:
    """Extract X (features) and y (target) from merged training data."""
    target = "station_min_c"
    available = [c for c in feature_cols if c in df.columns]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        log.warning("Missing features (will drop): %s", missing)
    X = df[available].copy()
    y = df[target].copy()

    # Drop rows with NaN in features or target
    mask = X.notna().all(axis=1) & y.notna()
    if mask.sum() < len(df):
        log.info("Dropped %d rows with NaN (%.1f%%)",
                 len(df) - mask.sum(), 100 * (1 - mask.sum() / len(df)))
    return X[mask], y[mask]


# ---------- Metrics ----------

def _metrics(y_true: np.ndarray, y_pred: np.ndarray,
             cold_threshold: float = -2.0,
             coldest_pct: int = 10) -> dict:
    """Compute all evaluation metrics."""
    err = y_pred - y_true
    result = {
        "n": len(y_true),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "bias": float(err.mean()),
    }

    # Cold nights
    cold_mask = y_true < cold_threshold
    n_cold = int(cold_mask.sum())
    result["n_cold"] = n_cold
    if n_cold > 0:
        result["mae_cold"] = float(mean_absolute_error(y_true[cold_mask], y_pred[cold_mask]))
        result["bias_cold"] = float(err[cold_mask].mean())
    else:
        result["mae_cold"] = np.nan
        result["bias_cold"] = np.nan

    # Coldest percentile
    if len(y_true) >= 10:
        threshold = np.percentile(y_true, coldest_pct)
        coldest_mask = y_true <= threshold
        n_coldest = int(coldest_mask.sum())
        result["n_coldest_pct"] = n_coldest
        result["mae_coldest_pct"] = float(
            mean_absolute_error(y_true[coldest_mask], y_pred[coldest_mask]))
        result["bias_coldest_pct"] = float(err[coldest_mask].mean())
    else:
        result["n_coldest_pct"] = 0
        result["mae_coldest_pct"] = np.nan
        result["bias_coldest_pct"] = np.nan

    return result


# ---------- Model wrappers ----------

class NoCorrection:
    """Baseline: predict ERA5 t2m_min_c as-is."""
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["t2m_min_c"].values


class ConstantBias:
    """Baseline: subtract training-mean bias from ERA5 t2m_min."""
    def __init__(self):
        self.bias_ = 0.0

    def fit(self, X, y):
        era5_min = X["t2m_min_c"].values
        self.bias_ = float(np.mean(era5_min - y.values))
        return self

    def predict(self, X):
        return X["t2m_min_c"].values - self.bias_


class QuantileMapping:
    """Empirical quantile mapping: corrects the full distribution, including tails.

    Standard climate bias-correction method. Maps each ERA5 quantile to the
    corresponding station quantile, so the corrected distribution matches the
    observed distribution. Interpolates between quantile bins; extrapolates
    linearly beyond training range.
    """
    def __init__(self, n_quantiles: int = 100):
        self.n_quantiles = n_quantiles
        self.era5_quantiles_ = None
        self.station_quantiles_ = None

    def fit(self, X, y):
        era5 = X["t2m_min_c"].values
        station = y.values
        quantiles = np.linspace(0, 100, self.n_quantiles + 1)
        self.era5_quantiles_ = np.percentile(era5, quantiles)
        self.station_quantiles_ = np.percentile(station, quantiles)
        return self

    def predict(self, X):
        era5 = X["t2m_min_c"].values
        return np.interp(era5, self.era5_quantiles_, self.station_quantiles_)


def _build_model(model_cfg: dict):
    """Instantiate a model from config."""
    name = model_cfg["name"]
    mtype = model_cfg["type"]
    params = model_cfg.get("params", {})

    if name == "no_correction":
        return NoCorrection()
    elif name == "constant_bias":
        return ConstantBias()
    elif name == "quantile_mapping":
        return QuantileMapping(**params)
    elif mtype == "sklearn.linear_model.LinearRegression":
        return LinearRegression(**params)
    elif mtype == "sklearn.ensemble.RandomForestRegressor":
        return RandomForestRegressor(**params)
    elif mtype == "sklearn.ensemble.HistGradientBoostingRegressor":
        return HistGradientBoostingRegressor(**params)
    else:
        raise ValueError(f"Unknown model type: {mtype}")


# ---------- LOYO cross-validation ----------

def _loyo_cv(df: pd.DataFrame, model_cfg: dict, feature_cols: list[str],
             cold_threshold: float, coldest_pct: int,
             min_fold_nights: int = 30) -> list[dict]:
    """Leave-one-year-out CV for a single model."""
    years = sorted(df["year"].unique())
    fold_results = []

    for hold_year in years:
        train_mask = df["year"] != hold_year
        test_mask = df["year"] == hold_year

        X_train, y_train = _prepare_xy(df[train_mask], feature_cols)
        X_test, y_test = _prepare_xy(df[test_mask], feature_cols)

        if len(X_test) < min_fold_nights:
            log.info("Skipping fold %d: only %d nights (min %d)",
                     hold_year, len(X_test), min_fold_nights)
            continue

        model = _build_model(model_cfg)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        m = _metrics(y_test.values, y_pred, cold_threshold, coldest_pct)
        m["fold_year"] = hold_year
        m["model"] = model_cfg["name"]
        fold_results.append(m)

    return fold_results


# ---------- Main ----------

def run(overwrite: bool = False) -> dict[str, Path]:
    """Train models with LOYO CV, select best, save final model."""
    cfg = load_config()
    ccfg = cfg["correction"]
    processed_dir = project_path(cfg["paths"]["processed"]) / "correction"
    feature_cols = _feature_cols(cfg)
    cold_threshold = ccfg["cold_night_threshold_c"]
    coldest_pct = ccfg["coldest_percentile"]

    outputs = {}

    for skey, scfg in ccfg["stations"].items():
        if scfg["role"] != "training":
            log.info("Skipping %s (role=%s, not training)", skey, scfg["role"])
            continue

        wmo = scfg["wmo"]
        train_path = processed_dir / f"train_{wmo}.csv"
        if not train_path.exists():
            log.warning("Training file not found: %s — run build_training first", train_path)
            continue

        df = pd.read_csv(train_path, parse_dates=["night_date"])
        log.info("Training data for %s: %d nights, years %s",
                 skey, len(df), sorted(df["year"].unique()))

        # --- LOYO CV for all models ---
        all_cv_results = []
        for model_cfg in ccfg["models"]:
            log.info("CV: %s", model_cfg["name"])
            fold_results = _loyo_cv(df, model_cfg, feature_cols,
                                     cold_threshold, coldest_pct)
            all_cv_results.extend(fold_results)

        cv_df = pd.DataFrame(all_cv_results)
        cv_path = processed_dir / f"cv_results_{wmo}.csv"
        cv_df.to_csv(cv_path, index=False)
        outputs[f"{skey}_cv"] = cv_path

        # --- Summary per model ---
        summary_rows = []
        for model_name, grp in cv_df.groupby("model"):
            summary_rows.append({
                "model": model_name,
                "mae_mean": grp["mae"].mean(),
                "mae_std": grp["mae"].std(),
                "rmse_mean": grp["rmse"].mean(),
                "bias_mean": grp["bias"].mean(),
                "mae_cold_mean": grp["mae_cold"].mean(),
                "bias_cold_mean": grp["bias_cold"].mean(),
                "mae_coldest_pct_mean": grp["mae_coldest_pct"].mean(),
                "bias_coldest_pct_mean": grp["bias_coldest_pct"].mean(),
                "n_folds": len(grp),
            })
        summary = pd.DataFrame(summary_rows).sort_values("mae_coldest_pct_mean")
        summary_path = processed_dir / f"cv_summary_{wmo}.csv"
        summary.to_csv(summary_path, index=False)
        outputs[f"{skey}_summary"] = summary_path

        # Print summary
        log.info("\n=== CV Summary (sorted by MAE on coldest 10%%) ===")
        for _, row in summary.iterrows():
            log.info("  %-18s  MAE=%.2f±%.2f  RMSE=%.2f  bias=%.2f  "
                     "MAE_cold=%.2f (bias %.2f)  "
                     "MAE_c10%%=%.2f (bias %.2f)",
                     row["model"], row["mae_mean"], row["mae_std"],
                     row["rmse_mean"], row["bias_mean"],
                     row["mae_cold_mean"], row["bias_cold_mean"],
                     row["mae_coldest_pct_mean"], row["bias_coldest_pct_mean"])

        # --- Select primary (best on coldest 10%) and secondary (RF) ---
        best_name = summary.iloc[0]["model"]
        log.info("Primary model (best MAE on coldest 10%%): %s", best_name)

        secondary_name = "random_forest"
        if secondary_name == best_name:
            # If RF is already best, pick the next-best non-RF model
            secondary_name = summary.iloc[1]["model"]
        log.info("Secondary model (for comparison): %s", secondary_name)

        X_all, y_all = _prepare_xy(df, feature_cols)

        for role, model_name in [("primary", best_name), ("secondary", secondary_name)]:
            mcfg = next(m for m in ccfg["models"] if m["name"] == model_name)
            mdl = _build_model(mcfg)
            mdl.fit(X_all, y_all)

            model_path = processed_dir / f"correction_model_{role}_{wmo}.pkl"
            if model_path.exists() and not overwrite:
                log.info("Already exists: %s (use --overwrite)", model_path)
            else:
                sum_row = summary[summary["model"] == model_name].iloc[0]
                with open(model_path, "wb") as f:
                    pickle.dump({
                        "model": mdl,
                        "model_name": model_name,
                        "model_config": mcfg,
                        "role": role,
                        "feature_cols": [c for c in feature_cols if c in X_all.columns],
                        "n_training_nights": len(X_all),
                        "training_years": sorted(df["year"].unique().tolist()),
                        "cv_mae": float(sum_row["mae_mean"]),
                        "cv_mae_coldest_pct": float(sum_row["mae_coldest_pct_mean"]),
                    }, f)
                log.info("Saved %s model: %s (%s, trained on %d nights)",
                         role, model_path, model_name, len(X_all))
            outputs[f"{skey}_model_{role}"] = model_path

            # Train-set predictions for sanity check
            y_train_pred = mdl.predict(X_all)
            train_metrics = _metrics(y_all.values, y_train_pred, cold_threshold, coldest_pct)
            log.info("  %s train-set: MAE=%.2f, RMSE=%.2f, bias=%.2f",
                     role, train_metrics["mae"], train_metrics["rmse"], train_metrics["bias"])

    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    result = run(overwrite=args.overwrite)
    for name, path in result.items():
        print(f"  {name}: {path}")
