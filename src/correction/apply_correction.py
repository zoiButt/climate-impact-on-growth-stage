"""Apply the trained correction model to holdout years and the full grid.

1. Station cell: predict corrected min for 2016/2025, compare to actual station.
2. Tokat cell: same, as spatial generalization test (indicative only).
3. Province grid (362 cells): extract night features from interim files, predict
   corrected min, compute hourly shift, recount hours_below_crit, reclassify
   risk (B and C baselines).

The hourly shift method:
  For each night, shift = predicted_min - ERA5_min.
  Shifted hourly t2m = original + shift.
  Then recount hours where shifted_t2m < critical_temp.
  ASSUMPTION: bias is approximately constant across all hours of a night.

Run:  python -m src.correction.apply_correction [--overwrite]
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.config.settings import load_config, project_path, season_config
from src.correction.station_data import assign_night_date, _night_hours_in_window
from src.correction.train_models import _metrics, QuantileMapping, NoCorrection, ConstantBias
from src.models.frost_risk import (
    classify_risk, apply_snow_rule,
)

log = logging.getLogger(__name__)

TZ_LOCAL = "Europe/Istanbul"


# ---------- Feature extraction from grid interim files ----------

def _extract_grid_night_features(
    ds: xr.Dataset,
    i: int, j: int,
    hour_indices: list[int],
    night_date: str,
    start_local: int,
    end_local: int,
) -> dict | None:
    """Extract night features for one cell × one night from an interim dataset.

    Returns a dict of features matching the correction model input, or None.
    """
    # Get hourly values for this night
    t2m_night = ds["t2m_c"].values[hour_indices, i, j]
    if np.all(np.isnan(t2m_night)):
        return None

    min_idx = int(np.nanargmin(t2m_night))
    min_ti = hour_indices[min_idx]

    rec = {
        "t2m_min_c": float(np.nanmin(t2m_night)),
    }

    # skt minimum
    if "skt_c" in ds:
        skt_night = ds["skt_c"].values[hour_indices, i, j]
        rec["skt_min_c"] = float(np.nanmin(skt_night))

    # d2m minimum
    if "d2m_c" in ds:
        d2m_night = ds["d2m_c"].values[hour_indices, i, j]
        rec["d2m_min_c"] = float(np.nanmin(d2m_night))

    # Wind speed
    if "ws10" in ds:
        ws_night = ds["ws10"].values[hour_indices, i, j]
        rec["ws10_mean"] = float(np.nanmean(ws_night))
        rec["ws10_min"] = float(np.nanmin(ws_night))

    # Snow at min hour
    if "snow_depth_cm" in ds:
        rec["snow_depth_cm"] = float(ds["snow_depth_cm"].values[min_ti, i, j])

    # RH at min hour
    if "rh2m" in ds:
        rec["rh2m_at_min"] = float(ds["rh2m"].values[min_ti, i, j])

    # t2m–d2m spread at min hour
    if "t2m_c" in ds and "d2m_c" in ds:
        rec["t2m_d2m_spread"] = float(
            ds["t2m_c"].values[min_ti, i, j] - ds["d2m_c"].values[min_ti, i, j]
        )

    # DEM
    if "dem_mean" in ds:
        rec["dem_mean"] = float(ds["dem_mean"].values[i, j])

    # Time features
    night_ts = pd.Timestamp(night_date)
    rec["hour_of_min"] = int(pd.Timestamp(ds["time"].values[min_ti]).hour)
    rec["doy"] = int(night_ts.timetuple().tm_yday)

    return rec


# ---------- Station holdout evaluation ----------

def evaluate_station_holdout(
    model_bundle: dict,
    holdout_path: Path,
    cfg: dict,
) -> pd.DataFrame:
    """Evaluate the correction model on holdout station data."""
    model = model_bundle["model"]
    feature_cols = model_bundle["feature_cols"]
    ccfg = cfg["correction"]

    df = pd.read_csv(holdout_path, parse_dates=["night_date"])
    if df.empty:
        return pd.DataFrame()

    X = df[feature_cols].copy()
    y = df["station_min_c"]

    # Drop NaN rows
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask], y[mask]
    df_valid = df[mask].copy()

    if len(X) == 0:
        return pd.DataFrame()

    y_pred = model.predict(X)
    df_valid["predicted_min_c"] = y_pred
    df_valid["era5_min_c"] = df_valid["t2m_min_c"]
    df_valid["correction_shift_c"] = y_pred - df_valid["t2m_min_c"].values

    return df_valid


# ---------- Grid correction ----------

def correct_grid(
    risk_df: pd.DataFrame,
    ds: xr.Dataset,
    model_bundle: dict,
    cfg: dict,
    season: int,
) -> pd.DataFrame:
    """Apply correction to all grid cells for a given season.

    Takes the existing risk_cell_night.csv (uncorrected) and adds corrected
    columns: corrected_min_t2m_c, corrected_hours_below_crit, corrected_risk_B,
    corrected_risk_C.
    """
    model = model_bundle["model"]
    feature_cols = model_bundle["feature_cols"]
    ccfg = cfg["correction"]
    rcfg = cfg["risk_score"]
    exc_deg = rcfg["exceedance_moderate_deg"]
    dur_hrs = rcfg["duration_threshold_hours"]
    snow_thresh = rcfg["snow_insulation_depth_cm"]
    night_cfg = ccfg["night_window"]
    start_local = night_cfg["start_local"]
    end_local = night_cfg["end_local"]

    # Build time index for night window assignment
    times = pd.to_datetime(ds["time"].values, utc=True)
    local_times = times.tz_convert(TZ_LOCAL)

    # Map: (lat_val, lon_val, night_date_str) → list of time indices
    night_hour_map: dict[tuple, list[int]] = {}
    for ti, lt in enumerate(local_times):
        nd = assign_night_date(lt, start_local, end_local)
        if nd is not None:
            # Get lat/lon for all cells — we'll use them below
            night_hour_map.setdefault(str(nd.date()), []).append(ti)

    corrected_rows = []
    n_corrected = 0
    n_skipped = 0

    for idx, row in risk_df.iterrows():
        night_date = str(row["night_date"])
        lat_val = row["lat"]
        lon_val = row["lon"]

        # Find cell indices in the dataset
        lat_idx = int(np.abs(ds["latitude"].values - lat_val).argmin())
        lon_idx = int(np.abs(ds["longitude"].values - lon_val).argmin())

        # Get hour indices for this night
        hour_indices = night_hour_map.get(night_date, [])
        if not hour_indices:
            corrected_rows.append(_copy_uncorrected(row))
            n_skipped += 1
            continue

        # Extract night features
        features = _extract_grid_night_features(
            ds, lat_idx, lon_idx, hour_indices, night_date,
            start_local, end_local,
        )
        if features is None:
            corrected_rows.append(_copy_uncorrected(row))
            n_skipped += 1
            continue

        # Build feature DataFrame for prediction
        feat_df = pd.DataFrame([features])
        available_cols = [c for c in feature_cols if c in feat_df.columns]
        if not available_cols:
            corrected_rows.append(_copy_uncorrected(row))
            n_skipped += 1
            continue

        # Fill missing features with NaN
        for c in feature_cols:
            if c not in feat_df.columns:
                feat_df[c] = np.nan

        try:
            predicted_min = float(model.predict(feat_df[feature_cols])[0])
        except Exception:
            corrected_rows.append(_copy_uncorrected(row))
            n_skipped += 1
            continue

        # Compute shift
        era5_min = features["t2m_min_c"]
        shift = predicted_min - era5_min

        # Apply shift to hourly t2m and recount hours below critical
        t2m_night = ds["t2m_c"].values[hour_indices, lat_idx, lon_idx]
        corrected_t2m = t2m_night + shift
        corrected_min = float(np.nanmin(corrected_t2m))

        # Recount hours below critical temp (central estimate)
        crit = row.get("critical_temp_c")
        if pd.notna(crit):
            h_crit_corr = int((corrected_t2m < crit).sum())
        else:
            h_crit_corr = 0

        # Reclassify risk B (stage, no snow)
        risk_B_corr = classify_risk(corrected_min, h_crit_corr, crit, exc_deg, dur_hrs)

        # Reclassify risk C (stage + snow)
        snow_depth = row.get("snow_depth_cm", 0.0)
        risk_C_corr = apply_snow_rule(risk_B_corr, snow_depth, snow_thresh)

        # Also handle best/worst case
        crit_best = row.get("critical_temp_best_c")
        crit_worst = row.get("critical_temp_worst_c")
        h_crit_best_corr = int((corrected_t2m < crit_best).sum()) if pd.notna(crit_best) else 0
        h_crit_worst_corr = int((corrected_t2m < crit_worst).sum()) if pd.notna(crit_worst) else 0
        risk_B_best_corr = classify_risk(corrected_min, h_crit_best_corr, crit_best, exc_deg, dur_hrs)
        risk_B_worst_corr = classify_risk(corrected_min, h_crit_worst_corr, crit_worst, exc_deg, dur_hrs)
        risk_C_best_corr = apply_snow_rule(risk_B_best_corr, snow_depth, snow_thresh)
        risk_C_worst_corr = apply_snow_rule(risk_B_worst_corr, snow_depth, snow_thresh)

        corrected_rows.append({
            **row.to_dict(),
            "corrected_min_t2m_c": round(corrected_min, 2),
            "correction_shift_c": round(shift, 2),
            "corrected_hours_below_crit": h_crit_corr,
            "corrected_risk_B": risk_B_corr,
            "corrected_risk_C": risk_C_corr,
            "corrected_risk_B_best": risk_B_best_corr,
            "corrected_risk_B_worst": risk_B_worst_corr,
            "corrected_risk_C_best": risk_C_best_corr,
            "corrected_risk_C_worst": risk_C_worst_corr,
        })
        n_corrected += 1

    log.info("Grid correction: %d cells corrected, %d skipped", n_corrected, n_skipped)
    return pd.DataFrame(corrected_rows)


def _copy_uncorrected(row: pd.Series) -> dict:
    """Copy row unchanged, filling correction columns with original values."""
    d = row.to_dict()
    d["corrected_min_t2m_c"] = d.get("min_t2m_c")
    d["correction_shift_c"] = 0.0
    d["corrected_hours_below_crit"] = d.get("hours_below_crit", 0)
    d["corrected_risk_B"] = d.get("risk_B")
    d["corrected_risk_C"] = d.get("risk_C")
    d["corrected_risk_B_best"] = d.get("risk_B_best")
    d["corrected_risk_B_worst"] = d.get("risk_B_worst")
    d["corrected_risk_C_best"] = d.get("risk_C_best")
    d["corrected_risk_C_worst"] = d.get("risk_C_worst")
    return d


# ---------- Main ----------

def _load_model(processed_dir: Path, role: str, wmo: int) -> dict:
    """Load a saved model bundle by role (primary or secondary)."""
    model_path = processed_dir / f"correction_model_{role}_{wmo}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\nRun train_models first."
        )
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    log.info("Loaded %s model: %s (CV MAE=%.2f, MAE_c10%%=%.2f, %d nights)",
             role, bundle["model_name"], bundle["cv_mae"],
             bundle.get("cv_mae_coldest_pct", float("nan")),
             bundle["n_training_nights"])
    return bundle


def run(overwrite: bool = False) -> dict[str, Path]:
    """Apply correction to holdout stations and grid."""
    cfg = load_config()
    ccfg = cfg["correction"]
    processed_dir = project_path(cfg["paths"]["processed"]) / "correction"
    holdout_years = ccfg["holdout_years"]

    # Load both primary and secondary models
    training_station = next(
        s for s in ccfg["stations"].values() if s["role"] == "training"
    )
    wmo = training_station["wmo"]
    models = {}
    for role in ["primary", "secondary"]:
        models[role] = _load_model(processed_dir, role, wmo)

    outputs = {}

    # --- Part 1: Station holdout evaluation (both models) ---
    for skey, scfg in ccfg["stations"].items():
        s_wmo = scfg["wmo"]
        holdout_path = processed_dir / f"holdout_{s_wmo}.csv"
        if not holdout_path.exists():
            log.warning("No holdout file for %s — skipping", skey)
            continue

        log.info("\n=== Station holdout: %s (WMO %s) ===", skey, s_wmo)

        for role, bundle in models.items():
            eval_df = evaluate_station_holdout(bundle, holdout_path, cfg)
            if eval_df.empty:
                continue

            eval_path = processed_dir / f"holdout_eval_{role}_{s_wmo}.csv"
            if not eval_path.exists() or overwrite:
                eval_df.to_csv(eval_path, index=False)
            outputs[f"{skey}_eval_{role}"] = eval_path

            log.info("  --- %s (%s) ---", role, bundle["model_name"])

            for year, grp in eval_df.groupby("year"):
                y_true = grp["station_min_c"].values
                y_pred_corr = grp["predicted_min_c"].values
                y_pred_uncorr = grp["era5_min_c"].values
                m_corr = _metrics(y_true, y_pred_corr,
                                  ccfg["cold_night_threshold_c"], ccfg["coldest_percentile"])
                m_uncorr = _metrics(y_true, y_pred_uncorr,
                                    ccfg["cold_night_threshold_c"], ccfg["coldest_percentile"])
                log.info("    %s %d (n=%d): Uncorr MAE=%.2f bias=%.2f | "
                         "%s MAE=%.2f bias=%.2f",
                         skey, year, m_corr["n"],
                         m_uncorr["mae"], m_uncorr["bias"],
                         bundle["model_name"],
                         m_corr["mae"], m_corr["bias"])
                if m_corr["n_cold"] > 0:
                    log.info("      Cold (<-2°C, n=%d): Uncorr MAE=%.2f bias=%.2f | "
                             "%s MAE=%.2f bias=%.2f",
                             m_corr["n_cold"],
                             m_uncorr["mae_cold"], m_uncorr["bias_cold"],
                             bundle["model_name"],
                             m_corr["mae_cold"], m_corr["bias_cold"])
                if m_corr["n_coldest_pct"] > 0:
                    log.info("      Coldest 10%% (n=%d): Uncorr MAE=%.2f bias=%.2f | "
                             "%s MAE=%.2f bias=%.2f",
                             m_corr["n_coldest_pct"],
                             m_uncorr["mae_coldest_pct"], m_uncorr["bias_coldest_pct"],
                             bundle["model_name"],
                             m_corr["mae_coldest_pct"], m_corr["bias_coldest_pct"])

    # --- Part 2: Grid correction for holdout years (primary model only for grid) ---
    primary_bundle = models["primary"]
    for year in holdout_years:
        sc = season_config(year)
        risk_path = project_path(sc["processed_dir"]) / "risk_cell_night.csv"
        if not risk_path.exists():
            log.warning("No risk file for %d: %s — skipping grid correction", year, risk_path)
            continue

        risk_df = pd.read_csv(risk_path)
        # Filter to non-dormant spring cells
        spring_df = risk_df[~risk_df["dormant"]].copy()
        log.info("\nGrid %d: %d spring cell-nights to correct", year, len(spring_df))

        # Open interim dataset
        interim_path = project_path(sc["interim_file"])
        if not interim_path.exists():
            log.warning("Interim file not found: %s", interim_path)
            continue

        ds = xr.open_dataset(interim_path)

        corrected_df = correct_grid(spring_df, ds, primary_bundle, cfg, year)
        ds.close()

        # Combine with dormant rows (unchanged)
        dormant_df = risk_df[risk_df["dormant"]].copy()
        for col in ["corrected_min_t2m_c", "correction_shift_c",
                     "corrected_hours_below_crit", "corrected_risk_B",
                     "corrected_risk_C", "corrected_risk_B_best",
                     "corrected_risk_B_worst", "corrected_risk_C_best",
                     "corrected_risk_C_worst"]:
            if col not in dormant_df.columns:
                dormant_df[col] = dormant_df.get(
                    col.replace("corrected_", "").replace("correction_shift_c", "min_t2m_c"),
                    np.nan
                )

        full_df = pd.concat([corrected_df, dormant_df], ignore_index=True)
        full_df = full_df.sort_values(["night_date", "lat", "lon"]).reset_index(drop=True)

        out_path = processed_dir / f"risk_corrected_{year}.csv"
        if not out_path.exists() or overwrite:
            full_df.to_csv(out_path, index=False)
            log.info("Saved corrected risk: %s (%d rows)", out_path, len(full_df))
        outputs[f"grid_{year}"] = out_path

        # --- Summary comparison ---
        _print_risk_comparison(spring_df, corrected_df, year)

    return outputs


def _print_risk_comparison(original: pd.DataFrame, corrected: pd.DataFrame,
                           year: int) -> None:
    """Print before/after risk summary."""
    for baseline in ["B", "C"]:
        orig_col = f"risk_{baseline}"
        corr_col = f"corrected_risk_{baseline}"
        if orig_col not in original.columns or corr_col not in corrected.columns:
            continue

        log.info("\n--- %d Baseline %s: uncorrected vs corrected ---", year, baseline)
        for level in ["high", "moderate", "low", "none_no_exceedance"]:
            n_orig = (original[orig_col] == level).sum()
            n_corr = (corrected[corr_col] == level).sum()
            pct_orig = 100 * n_orig / len(original) if len(original) > 0 else 0
            pct_corr = 100 * n_corr / len(corrected) if len(corrected) > 0 else 0
            log.info("  %-20s  %5d (%5.1f%%)  →  %5d (%5.1f%%)",
                     level, n_orig, pct_orig, n_corr, pct_corr)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    result = run(overwrite=args.overwrite)
    for name, path in result.items():
        print(f"  {name}: {path}")
