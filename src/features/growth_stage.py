"""Phase 7: growth stage model — scaled thermal time calibrated from satellite phenology.

Computes growing degree days (GDD, base 0 °C) from 1 January 2025 per ERA5-Land
cell, assigns growth stages using thresholds calibrated from Sentinel-2 NDVI
phenology dates, and builds summary tables for key frost periods.

Calibration method (two-anchor interpolation):
  - Anchor 1: median GDD at observed NDVI green-up across reliable districts
    → maps to approx. end of tillering / start of stem elongation (jointing)
  - Anchor 2: median GDD at observed NDVI peak across reliable districts
    → maps to approx. heading to early flowering (maximum canopy cover)
  - Booting: interpolated between anchors using USA-NPN relative spacing
  - Flowering: extrapolated after heading using USA-NPN relative spacing
  - End of season: median GDD at observed NDVI end-of-season date

Wheat and barley use ONE combined cereal calendar (satellite cannot separate them).
This is a known limitation; barley typically develops earlier.

Produces:
  data/processed/growth_stage_daily.csv   — per cell, day
  data/processed/growth_stage_summary.csv — key frost periods by district

Run:  python -m src.features.growth_stage [--overwrite]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.config.settings import load_config, project_path, season_config

log = logging.getLogger(__name__)

# Stage order — used for validation and display
STAGE_ORDER = [
    "tillering",
    "jointing",
    "booting",
    "heading",
    "flowering",
    "end_of_season",
]


# ------------------------------------------------------------------
# Pure computation functions (no I/O, unit-testable)
# ------------------------------------------------------------------

def compute_gdd_daily(
    tmin: np.ndarray, tmax: np.ndarray, base_temp: float,
) -> np.ndarray:
    """Daily GDD: max(0, (Tmax + Tmin) / 2 - Tbase).

    Parameters
    ----------
    tmin, tmax : 1-D arrays of daily min/max temperature (°C)
    base_temp : base temperature (°C), typically 0 for wheat/barley

    Returns
    -------
    1-D array of daily GDD values (non-negative)
    """
    tavg = (tmax + tmin) / 2.0
    gdd = tavg - base_temp
    return np.maximum(gdd, 0.0)


def accumulate_gdd(
    daily_gdd: np.ndarray, start_index: int,
) -> np.ndarray:
    """Cumulative GDD from start date. Before start = 0.

    Parameters
    ----------
    daily_gdd : 1-D array of daily GDD
    start_index : index into daily_gdd where accumulation starts (inclusive)

    Returns
    -------
    1-D array of cumulative GDD (same length as daily_gdd)
    """
    cum = np.zeros_like(daily_gdd)
    if start_index < len(daily_gdd):
        cum[start_index:] = np.cumsum(daily_gdd[start_index:])
    return cum


def assign_stage(gdd_cumulative: float, thresholds: dict[str, float]) -> str:
    """Return current growth stage given cumulative GDD and ordered thresholds.

    Walks backward through thresholds; returns the highest stage reached.
    If GDD hasn't reached the first threshold (jointing), returns 'tillering'.
    """
    for stage in reversed(list(thresholds.keys())):
        if gdd_cumulative >= thresholds[stage]:
            return stage
    return "tillering"


def assign_stages_array(
    gdd_cumulative: np.ndarray, thresholds: dict[str, float],
) -> list[str]:
    """Vectorised stage assignment for a full daily series."""
    return [assign_stage(float(g), thresholds) for g in gdd_cumulative]


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------

def _load_preseason_t2m_c(cfg: dict, season: int = 2025) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load preseason raw files, extract t2m, convert K->C.

    Returns (t2m_c, times, lats, lons) where t2m_c is (time, lat, lon).
    """
    sc = season_config(season)
    raw_dir = project_path(sc["preseason_raw_dir"])
    files = sorted(raw_dir.glob("era5land_preseason_sivas_*.nc"))
    if not files:
        raise FileNotFoundError(f"No preseason files in {raw_dir}")

    datasets = []
    for f in files:
        with xr.open_dataset(f) as ds:
            datasets.append(ds.load())
    ds = xr.concat(datasets, dim="time").sortby("time")

    kelvin_offset = cfg["preprocessing"]["kelvin_offset"]
    t2m_c = ds["t2m"].values - kelvin_offset
    times = ds["time"].values.copy()
    lats = ds["latitude"].values.copy()
    lons = ds["longitude"].values.copy()
    return t2m_c, times, lats, lons


def _load_pilot_t2m_c(cfg: dict, season: int = 2025) -> tuple[np.ndarray, np.ndarray]:
    """Load pilot interim file, extract t2m_c.

    Returns (t2m_c, times) where t2m_c is (time, lat, lon).
    """
    sc = season_config(season)
    with xr.open_dataset(project_path(sc["interim_file"])) as ds:
        t2m_c = ds["t2m_c"].values.copy()
        times = ds["time"].values.copy()
    return t2m_c, times


def load_daily_temperatures(cfg: dict, season: int = 2025) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build continuous daily Tmin/Tmax from preseason + pilot hourly data.

    Returns (tmin, tmax, dates, lats, lons) where tmin/tmax are (n_days, lat, lon).
    """
    t2m_pre, times_pre, lats, lons = _load_preseason_t2m_c(cfg, season=season)
    t2m_pil, times_pil = _load_pilot_t2m_c(cfg, season=season)

    # Concatenate along time
    t2m_all = np.concatenate([t2m_pre, t2m_pil], axis=0)
    times_all = np.concatenate([times_pre, times_pil])

    # Daily aggregation (UTC dates)
    dates_all = pd.DatetimeIndex(times_all).date
    unique_dates = np.array(sorted(set(dates_all)))
    n_days = len(unique_dates)
    n_lat, n_lon = len(lats), len(lons)

    tmin = np.full((n_days, n_lat, n_lon), np.nan)
    tmax = np.full((n_days, n_lat, n_lon), np.nan)

    date_to_idx = {d: i for i, d in enumerate(unique_dates)}
    for d in unique_dates:
        mask = dates_all == d
        day_data = t2m_all[mask]
        idx = date_to_idx[d]
        tmin[idx] = day_data.min(axis=0)
        tmax[idx] = day_data.max(axis=0)

    log.info("Daily temperatures: %d days (%s to %s), %d x %d grid",
             n_days, unique_dates[0], unique_dates[-1], n_lat, n_lon)
    return tmin, tmax, unique_dates, lats, lons


# ------------------------------------------------------------------
# Calibration
# ------------------------------------------------------------------

def calibrate_thresholds(cfg: dict) -> dict[str, float]:
    """Compute stage thresholds from satellite phenology + GDD data.

    Two-anchor interpolation:
      jointing  = median GDD at observed green-up (reliable districts)
      heading   = median GDD at observed NDVI peak (reliable districts)
      booting   = interpolated using USA-NPN relative spacing
      flowering = extrapolated using USA-NPN relative spacing
      end_of_season = median GDD at observed NDVI end-of-season

    Tillering is NOT a GDD threshold — it is the default stage for any
    cell that has passed green-up but not yet reached jointing GDD.

    Returns dict of {stage: gdd_threshold}, strictly increasing.
    """
    gcfg = cfg["growth_stage"]
    pheno_path = project_path(cfg["sentinel2"]["phenology_csv"])
    cereal_path = project_path(cfg["cereal_mask"]["output_district"])

    pheno = pd.read_csv(pheno_path)
    cereal = pd.read_csv(cereal_path)
    pheno = pheno.merge(cereal[["district", "cereal_area_km2"]], on="district", how="left")

    min_area = gcfg["calibration"]["min_cereal_area_km2"]
    reliable = pheno[pheno["cereal_area_km2"] >= min_area].copy()
    log.info("Calibration: %d reliable districts (cereal >= %.0f km2)",
             len(reliable), min_area)

    # Calibration always uses 2025 data
    tmin, tmax, dates, lats, lons = load_daily_temperatures(cfg, season=2025)
    base_temp = gcfg["gdd"]["base_temp_c"]
    date_to_idx = {d: i for i, d in enumerate(dates)}

    # Find Jan 1 index
    sc_cal = season_config(2025)
    jan1 = pd.Timestamp(sc_cal["jan1"]).date()
    if jan1 not in date_to_idx:
        raise ValueError(f"Jan 1 {2025} not in data range")
    jan1_idx = date_to_idx[jan1]

    # Load district map (read-only, close before proceeding)
    with xr.open_dataset(project_path(sc_cal["interim_file"])) as interim:
        district_map = interim["district"].values.copy()

    # Compute cumulative GDD per cell
    n_days = len(dates)
    gdd_cum = np.zeros((n_days, len(lats), len(lons)))
    for i in range(len(lats)):
        for j in range(len(lons)):
            dg = compute_gdd_daily(tmin[:, i, j], tmax[:, i, j], base_temp)
            gdd_cum[:, i, j] = accumulate_gdd(dg, jan1_idx)

    # Compute district-mean GDD at phenology dates
    def district_gdd_at(district, date_str):
        if pd.isna(date_str):
            return np.nan
        d = pd.Timestamp(date_str).date()
        if d not in date_to_idx:
            return np.nan
        dmask = district_map == district
        return float(gdd_cum[date_to_idx[d]][dmask].mean())

    reliable["gdd_greenup"] = reliable.apply(
        lambda r: district_gdd_at(r["district"], r["greenup_date"]), axis=1)
    reliable["gdd_peak"] = reliable.apply(
        lambda r: district_gdd_at(r["district"], r["peak_date"]), axis=1)
    reliable["gdd_eos"] = reliable.apply(
        lambda r: district_gdd_at(r["district"], r["end_of_season_date"]), axis=1)

    jointing = float(reliable["gdd_greenup"].dropna().median())
    heading = float(reliable["gdd_peak"].dropna().median())
    eos = float(reliable["gdd_eos"].dropna().median())

    log.info("Per-district GDD at S2 green-up (jointing calibration):")
    for _, r in reliable.iterrows():
        log.info("  %s: %.1f GDD (green-up %s)",
                 r["district"], r["gdd_greenup"], r["greenup_date"])
    log.info("Jointing threshold (median GDD at green-up): %.1f GDD", jointing)

    # USA-NPN reference thresholds (base 0 C from Jan 1)
    npn_jointing = gcfg["calibration"]["npn_jointing"]
    npn_booting = gcfg["calibration"]["npn_booting"]
    npn_heading = gcfg["calibration"]["npn_heading"]
    npn_flowering = gcfg["calibration"]["npn_flowering"]

    span = heading - jointing
    npn_span = npn_heading - npn_jointing

    booting = jointing + (npn_booting - npn_jointing) / npn_span * span
    flowering = heading + (npn_flowering - npn_heading) / npn_span * span

    thresholds = {
        "jointing": round(jointing),
        "booting": round(booting),
        "heading": round(heading),
        "flowering": round(flowering),
        "end_of_season": round(eos),
    }

    # Verify strictly increasing
    vals = list(thresholds.values())
    for i in range(len(vals) - 1):
        if vals[i] >= vals[i + 1]:
            raise ValueError(
                f"Thresholds not strictly increasing: {thresholds}. "
                "Calibration failed — check phenology data."
            )

    log.info("Calibrated thresholds (GDD base 0 C from Jan 1):")
    for stage, val in thresholds.items():
        log.info("  %s: %d C-days", stage, val)

    return thresholds


# ------------------------------------------------------------------
# Leave-one-district-out validation
# ------------------------------------------------------------------

def leave_one_out_validation(cfg: dict) -> pd.DataFrame:
    """Leave-one-district-out cross-validation for green-up and peak dates.

    For each reliable district, compute thresholds from the other N-1,
    then predict its green-up and peak date from its own GDD curve.
    Reports MAE in days for both.
    """
    gcfg = cfg["growth_stage"]
    pheno_path = project_path(cfg["sentinel2"]["phenology_csv"])
    cereal_path = project_path(cfg["cereal_mask"]["output_district"])

    pheno = pd.read_csv(pheno_path)
    cereal = pd.read_csv(cereal_path)
    pheno = pheno.merge(cereal[["district", "cereal_area_km2"]], on="district", how="left")

    min_area = gcfg["calibration"]["min_cereal_area_km2"]
    reliable = pheno[pheno["cereal_area_km2"] >= min_area].copy()

    # LOO always uses 2025 data
    tmin, tmax, dates, lats, lons = load_daily_temperatures(cfg, season=2025)
    base_temp = gcfg["gdd"]["base_temp_c"]
    date_to_idx = {d: i for i, d in enumerate(dates)}
    sc_cal = season_config(2025)
    jan1_idx = date_to_idx[pd.Timestamp(sc_cal["jan1"]).date()]

    with xr.open_dataset(project_path(sc_cal["interim_file"])) as interim:
        district_map = interim["district"].values.copy()

    # Precompute cumulative GDD per cell
    gdd_cum = np.zeros((len(dates), len(lats), len(lons)))
    for i in range(len(lats)):
        for j in range(len(lons)):
            dg = compute_gdd_daily(tmin[:, i, j], tmax[:, i, j], base_temp)
            gdd_cum[:, i, j] = accumulate_gdd(dg, jan1_idx)

    # Precompute district-mean GDD at each phenology date
    def dist_gdd_at(district, date_str):
        if pd.isna(date_str):
            return np.nan
        d = pd.Timestamp(date_str).date()
        if d not in date_to_idx:
            return np.nan
        dmask = district_map == district
        return float(gdd_cum[date_to_idx[d]][dmask].mean())

    reliable["gdd_greenup"] = reliable.apply(
        lambda r: dist_gdd_at(r["district"], r["greenup_date"]), axis=1)
    reliable["gdd_peak"] = reliable.apply(
        lambda r: dist_gdd_at(r["district"], r["peak_date"]), axis=1)

    # Precompute district-mean daily GDD curves
    dist_gdd_curves = {}
    for dist in reliable["district"]:
        dmask = district_map == dist
        dist_gdd_curves[dist] = gdd_cum[:, :, :].reshape(len(dates), -1)[:, dmask.ravel()].mean(axis=1)

    npn_jointing = gcfg["calibration"]["npn_jointing"]
    npn_booting = gcfg["calibration"]["npn_booting"]
    npn_heading = gcfg["calibration"]["npn_heading"]

    rows = []
    for idx, hold_out in reliable.iterrows():
        others = reliable[reliable.index != idx]
        loo_jointing_gdd = float(others["gdd_greenup"].dropna().median())
        loo_heading_gdd = float(others["gdd_peak"].dropna().median())

        dist = hold_out["district"]
        curve = dist_gdd_curves[dist]

        # Predict green-up date: first day GDD >= loo_jointing_gdd
        pred_greenup = None
        for d_i in range(len(dates)):
            if curve[d_i] >= loo_jointing_gdd:
                pred_greenup = dates[d_i]
                break

        # Predict peak date: first day GDD >= loo_heading_gdd
        pred_peak = None
        for d_i in range(len(dates)):
            if curve[d_i] >= loo_heading_gdd:
                pred_peak = dates[d_i]
                break

        obs_greenup = pd.Timestamp(hold_out["greenup_date"]).date() if pd.notna(hold_out["greenup_date"]) else None
        obs_peak = pd.Timestamp(hold_out["peak_date"]).date() if pd.notna(hold_out["peak_date"]) else None

        greenup_err = abs((pred_greenup - obs_greenup).days) if pred_greenup and obs_greenup else np.nan
        peak_err = abs((pred_peak - obs_peak).days) if pred_peak and obs_peak else np.nan

        rows.append({
            "district": dist,
            "obs_greenup": str(obs_greenup) if obs_greenup else None,
            "pred_greenup": str(pred_greenup) if pred_greenup else None,
            "greenup_error_days": greenup_err,
            "obs_peak": str(obs_peak) if obs_peak else None,
            "pred_peak": str(pred_peak) if pred_peak else None,
            "peak_error_days": peak_err,
        })

    loo_df = pd.DataFrame(rows)
    greenup_mae = loo_df["greenup_error_days"].dropna().mean()
    peak_mae = loo_df["peak_error_days"].dropna().mean()
    log.info("Leave-one-out MAE: green-up = %.1f days, peak = %.1f days",
             greenup_mae, peak_mae)
    return loo_df


# ------------------------------------------------------------------
# Ministry comparison
# ------------------------------------------------------------------

def compare_with_ministry(cfg: dict, thresholds: dict[str, float]) -> pd.DataFrame:
    """Compare model stage per month with Ministry phenology observations.

    Ministry reports describe state at END of month, so primary comparison
    uses last day. First and 15th shown for reference.
    """
    import calendar
    gcfg = cfg["growth_stage"]

    pheno_path = project_path("data/external/reports/sivas_phenology_2024_25.csv")
    if not pheno_path.exists():
        log.warning("Ministry phenology CSV not found, skipping comparison")
        return pd.DataFrame()

    ministry = pd.read_csv(pheno_path)

    # Ministry comparison always uses 2025 data
    tmin, tmax, dates, lats, lons = load_daily_temperatures(cfg, season=2025)
    base_temp = gcfg["gdd"]["base_temp_c"]
    date_to_idx = {d: i for i, d in enumerate(dates)}
    sc_cal = season_config(2025)
    jan1_idx = date_to_idx[pd.Timestamp(sc_cal["jan1"]).date()]

    interim = xr.open_dataset(project_path(sc_cal["interim_file"]))
    in_prov = interim["in_province"].values.astype(bool)
    interim.close()

    gdd_cum_all = np.zeros((len(dates), len(lats), len(lons)))
    for i in range(len(lats)):
        for j in range(len(lons)):
            dg = compute_gdd_daily(tmin[:, i, j], tmax[:, i, j], base_temp)
            gdd_cum_all[:, i, j] = accumulate_gdd(dg, jan1_idx)

    prov_gdd = gdd_cum_all.reshape(len(dates), -1)[:, in_prov.ravel()].mean(axis=1)

    def _stage_at(d):
        if d not in date_to_idx:
            return "N/A", -1
        gdd = prov_gdd[date_to_idx[d]]
        return assign_stage(gdd, thresholds), round(float(gdd))

    rows = []
    for _, mrow in ministry.iterrows():
        month = mrow["month"]
        try:
            yr, mo = month.split("-")
            yr, mo = int(yr), int(mo)
        except Exception:
            continue

        last_day = calendar.monthrange(yr, mo)[1]
        d1 = pd.Timestamp(f"{yr}-{mo:02d}-01").date()
        d15 = pd.Timestamp(f"{yr}-{mo:02d}-15").date()
        dlast = pd.Timestamp(f"{yr}-{mo:02d}-{last_day:02d}").date()

        s1, g1 = _stage_at(d1)
        s15, g15 = _stage_at(d15)
        slast, glast = _stage_at(dlast)

        stage_en = mrow.get("stage_en", mrow.get("stage_tr", ""))

        rows.append({
            "month": month,
            "ministry_stage": str(stage_en)[:80],
            "model_stage_1st": s1,
            "gdd_1st": g1,
            "model_stage_15th": s15,
            "gdd_15th": g15,
            "model_stage_last": slast,
            "gdd_last": glast,
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Orchestrator
# ------------------------------------------------------------------

def run(overwrite: bool = False, season: int = 2025,
        thresholds_override: dict[str, float] | None = None) -> dict[str, Path]:
    """Run growth-stage assignment.

    Parameters
    ----------
    season : int
        Spring year (e.g. 2025 or 2016).
    thresholds_override : dict, optional
        Pre-calibrated GDD thresholds to apply directly (skips calibration).
        Used for out-of-sample backtests (e.g. apply 2025 thresholds to 2016).
    """
    cfg = load_config()
    gcfg = cfg["growth_stage"]
    sc = season_config(season)
    proc_dir = project_path(sc["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    dest_daily = proc_dir / "growth_stage_daily.csv"
    dest_summary = proc_dir / "growth_stage_summary.csv"

    if dest_daily.exists() and dest_summary.exists() and not overwrite:
        log.info("Output files exist (use --overwrite to replace)")
        return {"daily": dest_daily, "summary": dest_summary}

    # Calibrate or reuse provided thresholds
    if thresholds_override is not None:
        thresholds = thresholds_override
        log.info("Using provided thresholds (out-of-sample): %s", thresholds)
    else:
        thresholds = calibrate_thresholds(cfg)

    # Load grid info from this season's interim file
    interim = xr.open_dataset(project_path(sc["interim_file"]))
    in_prov = interim["in_province"].values.astype(bool)
    district_arr = interim["district"].values
    interim.close()

    # Load daily temperatures for this season
    tmin, tmax, dates, lats, lons = load_daily_temperatures(cfg, season=season)
    date_strings = [str(d) for d in dates]
    date_to_idx = {d: i for i, d in enumerate(dates)}

    base_temp = gcfg["gdd"]["base_temp_c"]

    # Find Jan 1 start index
    jan1 = pd.Timestamp(sc["jan1"]).date()
    if jan1 not in date_to_idx:
        raise ValueError(f"Jan 1 {season} not in data range")
    jan1_idx = date_to_idx[jan1]

    # Build daily CSV rows — one combined cereal calendar
    # Include ±10 day uncertainty bands (LOO MAE ≈ 10 days)
    uncertainty_days = 10
    rows = []
    n_cells = 0
    n_days = len(dates)
    for i in range(len(lats)):
        for j in range(len(lons)):
            if not in_prov[i, j]:
                continue
            n_cells += 1
            lat = float(lats[i])
            lon = float(lons[j])
            dist = str(district_arr[i, j])
            cell_tmin = tmin[:, i, j]
            cell_tmax = tmax[:, i, j]

            daily_gdd = compute_gdd_daily(cell_tmin, cell_tmax, base_temp)
            cum_gdd = accumulate_gdd(daily_gdd, jan1_idx)
            stages = assign_stages_array(cum_gdd, thresholds)

            for d_idx in range(n_days):
                minus_idx = max(0, d_idx - uncertainty_days)
                plus_idx = min(n_days - 1, d_idx + uncertainty_days)
                rows.append({
                    "lat": lat,
                    "lon": lon,
                    "district": dist,
                    "date_utc": date_strings[d_idx],
                    "gdd_daily": round(float(daily_gdd[d_idx]), 2),
                    "gdd_cumulative": round(float(cum_gdd[d_idx]), 1),
                    "stage": stages[d_idx],
                    "stage_minus10d": stages[minus_idx],
                    "stage_plus10d": stages[plus_idx],
                })

    daily_df = pd.DataFrame(rows)
    log.info("Growth stage daily: %d rows from %d province cells", len(daily_df), n_cells)

    # Write daily CSV
    dest_daily.parent.mkdir(parents=True, exist_ok=True)
    daily_df.to_csv(dest_daily, index=False)
    log.info("Wrote %s", dest_daily.name)

    # --- Frost period summary (with frost event details) ---
    frost_events_path = proc_dir / "frost_events.csv"
    frost_events_df = None
    if frost_events_path.exists():
        frost_events_df = pd.read_csv(frost_events_path)
    summary_df = _build_frost_period_summary(daily_df, gcfg, frost_events_df, season=season)
    summary_df.to_csv(dest_summary, index=False)
    log.info("Wrote %s (%d rows)", dest_summary.name, len(summary_df))

    # --- LOO validation and Ministry comparison (2025 only) ---
    if season == 2025:
        loo_df = leave_one_out_validation(cfg)
        loo_path = project_path(gcfg["output_loo_validation"])
        loo_df.to_csv(loo_path, index=False)
        log.info("Wrote %s", loo_path.name)

        ministry_df = compare_with_ministry(cfg, thresholds)
        if not ministry_df.empty:
            ministry_path = project_path(gcfg["output_ministry_comparison"])
            ministry_df.to_csv(ministry_path, index=False)
            log.info("Wrote %s", ministry_path.name)
            log.info("Ministry comparison (reports describe END of month):")
            for _, r in ministry_df.iterrows():
                log.info("  %s: 1st=%s(%d) 15th=%s(%d) last=%s(%d) | ministry='%s'",
                         r["month"],
                         r["model_stage_1st"], r["gdd_1st"],
                         r["model_stage_15th"], r["gdd_15th"],
                         r["model_stage_last"], r["gdd_last"],
                         r["ministry_stage"][:45])

    return {"daily": dest_daily, "summary": dest_summary}


def _default_frost_periods(season: int) -> list[tuple[str, str, str]]:
    """Return season-specific frost periods for the summary table."""
    if season == 2025:
        return [
            ("april_9_13", "2025-04-09", "2025-04-13"),
            ("may_3_16", "2025-05-03", "2025-05-16"),
        ]
    elif season == 2016:
        return [
            ("april_15_25", "2016-04-15", "2016-04-25"),
            ("april_20_22", "2016-04-20", "2016-04-22"),
        ]
    else:
        return [
            (f"april_{season}", f"{season}-04-01", f"{season}-04-30"),
        ]


def _build_frost_period_summary(
    daily_df: pd.DataFrame, gcfg: dict,
    frost_events_df: pd.DataFrame | None = None,
    season: int = 2025,
) -> pd.DataFrame:
    """Summary of growth stages during key frost periods.

    Includes ±10 day stage uncertainty range and, when frost event data
    is available, min t2m/skt and snow depth/cover per district.
    """
    frost_periods = _default_frost_periods(season)

    # Build frost sensitivity lookup
    frost_sens = {}
    for crop in ["wheat", "barley"]:
        sens = gcfg["frost_sensitivity"][crop]
        frost_sens[crop] = {
            k: v for k, v in sens.items()
            if isinstance(v, (int, float))
        }

    # Stage → C-646 sensitivity key mapping
    stage_to_sens_key = {
        "tillering": "tillering",
        "jointing": "jointing",
        "booting": "boot",
        "heading": "heading",
        "flowering": "flowering",
    }

    # Precompute frost event summaries per district/period
    frost_lookup = {}
    if frost_events_df is not None:
        for period_name, start, end in frost_periods:
            starts = pd.to_datetime(frost_events_df["start_utc"])
            pf = frost_events_df[
                (starts >= start) &
                (starts < pd.Timestamp(end) + pd.Timedelta(days=1))
            ]
            for dist, dgrp in pf.groupby("district"):
                frost_lookup[(period_name, dist)] = {
                    "min_t2m_c": float(dgrp["min_t2m_c"].min()),
                    "min_skt_c": float(dgrp["min_skt_c"].min()),
                    "snow_depth_cm_at_min": float(dgrp["snow_depth_cm_at_min"].mean()),
                    "snow_cover_pct_at_min": float(dgrp["snow_cover_pct_at_min"].mean()),
                    "n_frost_events": len(dgrp),
                }

    rows = []
    for period_name, start, end in frost_periods:
        period_df = daily_df[
            (daily_df["date_utc"] >= start) & (daily_df["date_utc"] <= end)
        ]
        if period_df.empty:
            continue

        for district, grp in period_df.groupby("district"):
            stage_counts = grp["stage"].value_counts()
            dominant_stage = stage_counts.index[0]
            gdd_min = grp["gdd_cumulative"].min()
            gdd_max = grp["gdd_cumulative"].max()

            # ±10d uncertainty range
            minus10_counts = grp["stage_minus10d"].value_counts()
            plus10_counts = grp["stage_plus10d"].value_counts()

            sens_key = stage_to_sens_key.get(dominant_stage)
            critical_temp = frost_sens.get("wheat", {}).get(sens_key, np.nan) if sens_key else np.nan

            # Worst-case sensitivity (most advanced possible stage)
            plus10_stage = plus10_counts.index[0]
            plus10_sens_key = stage_to_sens_key.get(plus10_stage)
            worst_critical = frost_sens.get("wheat", {}).get(plus10_sens_key, np.nan) if plus10_sens_key else np.nan

            row = {
                "period": period_name,
                "period_start": start,
                "period_end": end,
                "district": district,
                "dominant_stage": dominant_stage,
                "stage_minus10d": minus10_counts.index[0],
                "stage_plus10d": plus10_stage,
                "gdd_min": round(float(gdd_min), 1),
                "gdd_max": round(float(gdd_max), 1),
                "critical_temp_c": critical_temp if not np.isnan(critical_temp) else None,
                "critical_temp_worst_c": worst_critical if not np.isnan(worst_critical) else None,
                "stages_present": ", ".join(stage_counts.index.tolist()),
            }

            # Add frost event data if available
            fl = frost_lookup.get((period_name, district))
            if fl:
                row.update(fl)

            rows.append(row)

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Phase 11: GDD gap-fill for forecast mode
# ------------------------------------------------------------------

def compute_stage_with_forecast(
    forecast_ds: xr.Dataset,
    cfg: dict,
    season: int = 2025,
    thresholds_override: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute growth stages using existing ERA5-Land data + forecast temperatures.

    For hindcast mode: ERA5-Land already covers the full period — use existing
    growth stages up to the forecast issue date, then extend GDD with forecast
    temperatures.

    For current-season mode: ERA5-Land may have a ~5-day lag. The gap is filled
    using the Open-Meteo archive API temperatures (fetched separately). This
    function takes whatever temperatures are in forecast_ds and uses them to
    extend the GDD curve.

    ASSUMPTION: Open-Meteo ERA5 archive temps (0.25°) ≈ ERA5-Land (0.1°) for
    GDD calculation. The GDD difference should be small but is not validated.

    Parameters
    ----------
    forecast_ds : xr.Dataset
        Forecast interim dataset (from forecast_preprocess.build_forecast_dataset).
        Must have t2m_c variable with (time, latitude, longitude) dimensions.
    cfg : project config dict
    season : spring year (default 2025)
    thresholds_override : pre-calibrated GDD thresholds (optional)

    Returns
    -------
    pd.DataFrame with the same schema as growth_stage_daily.csv
    (lat, lon, district, date_utc, gdd_daily, gdd_cumulative, stage,
     stage_minus10d, stage_plus10d)
    """
    gcfg = cfg["growth_stage"]
    sc = season_config(season)
    base_temp = gcfg["gdd"]["base_temp_c"]
    uncertainty_days = 10

    # Get thresholds — use override, config, or recalibrate as last resort
    if thresholds_override is not None:
        thresholds = thresholds_override
    elif "calibrated_thresholds" in gcfg:
        thresholds = dict(gcfg["calibrated_thresholds"])
        log.info("Using saved calibrated thresholds from config: %s", thresholds)
    else:
        thresholds = calibrate_thresholds(cfg)

    # Load existing ERA5-Land daily temperatures (preseason + pilot)
    try:
        tmin_era5, tmax_era5, dates_era5, lats, lons = load_daily_temperatures(cfg, season=season)
        has_era5 = True
        log.info("Loaded ERA5-Land daily temps: %d days (%s to %s)",
                 len(dates_era5), dates_era5[0], dates_era5[-1])
    except FileNotFoundError:
        has_era5 = False
        log.warning("No ERA5-Land data for season %d; using forecast data only", season)

    # Extract daily min/max from forecast dataset
    fc_t2m = forecast_ds["t2m_c"].values  # (time, lat, lon)
    fc_times = pd.DatetimeIndex(forecast_ds["time"].values)
    fc_dates_all = fc_times.date
    fc_unique_dates = np.array(sorted(set(fc_dates_all)))
    fc_lats = forecast_ds["latitude"].values
    fc_lons = forecast_ds["longitude"].values

    n_lat, n_lon = len(fc_lats), len(fc_lons)
    fc_tmin = np.full((len(fc_unique_dates), n_lat, n_lon), np.nan)
    fc_tmax = np.full((len(fc_unique_dates), n_lat, n_lon), np.nan)

    fc_date_to_idx = {d: i for i, d in enumerate(fc_unique_dates)}
    for d in fc_unique_dates:
        mask = fc_dates_all == d
        day_data = fc_t2m[mask]
        if day_data.size == 0:
            continue
        idx = fc_date_to_idx[d]
        fc_tmin[idx] = np.nanmin(day_data, axis=0)
        fc_tmax[idx] = np.nanmax(day_data, axis=0)

    # Merge: ERA5-Land up to its last date, then forecast for new dates
    if has_era5:
        era5_set = set(dates_era5)
        new_dates = [d for d in fc_unique_dates if d not in era5_set]
        if new_dates:
            new_indices = [fc_date_to_idx[d] for d in new_dates]
            all_dates = np.concatenate([dates_era5, np.array(new_dates)])
            all_tmin = np.concatenate([tmin_era5, fc_tmin[new_indices]], axis=0)
            all_tmax = np.concatenate([tmax_era5, fc_tmax[new_indices]], axis=0)
            log.info("Extended ERA5-Land with %d forecast days (%s to %s)",
                     len(new_dates), new_dates[0], new_dates[-1])
        else:
            all_dates = dates_era5
            all_tmin = tmin_era5
            all_tmax = tmax_era5
            log.info("No new dates from forecast (ERA5-Land already covers range)")
    else:
        all_dates = fc_unique_dates
        all_tmin = fc_tmin
        all_tmax = fc_tmax

    # Find Jan 1 index
    jan1 = pd.Timestamp(sc["jan1"]).date()
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    if jan1 not in date_to_idx:
        # Jan 1 may be before data range; start from first available date
        jan1_idx = 0
        log.warning("Jan 1 %d not in data; starting GDD from %s", season, all_dates[0])
    else:
        jan1_idx = date_to_idx[jan1]

    # Load district map from reference interim (read-only, close before proceeding)
    with xr.open_dataset(project_path(sc["interim_file"])) as interim:
        in_prov = interim["in_province"].values.astype(bool).copy()
        district_arr = interim["district"].values.copy()

    # Build daily CSV rows — same logic as run()
    n_days = len(all_dates)
    date_strings = [str(d) for d in all_dates]
    rows = []

    for i in range(n_lat):
        for j in range(n_lon):
            if not in_prov[i, j]:
                continue

            lat = round(float(fc_lats[i]), 2)
            lon = round(float(fc_lons[j]), 2)
            dist = str(district_arr[i, j])

            cell_tmin = all_tmin[:, i, j]
            cell_tmax = all_tmax[:, i, j]

            daily_gdd = compute_gdd_daily(cell_tmin, cell_tmax, base_temp)
            cum_gdd = accumulate_gdd(daily_gdd, jan1_idx)
            stages = assign_stages_array(cum_gdd, thresholds)

            for d_idx in range(n_days):
                minus_idx = max(0, d_idx - uncertainty_days)
                plus_idx = min(n_days - 1, d_idx + uncertainty_days)
                rows.append({
                    "lat": lat,
                    "lon": lon,
                    "district": dist,
                    "date_utc": date_strings[d_idx],
                    "gdd_daily": round(float(daily_gdd[d_idx]), 2),
                    "gdd_cumulative": round(float(cum_gdd[d_idx]), 1),
                    "stage": stages[d_idx],
                    "stage_minus10d": stages[minus_idx],
                    "stage_plus10d": stages[plus_idx],
                })

    df = pd.DataFrame(rows)
    log.info("Forecast growth stage: %d rows", len(df))
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--season", type=int, default=2025, help="Spring year (default 2025)")
    args = ap.parse_args()
    run(overwrite=args.overwrite, season=args.season)
