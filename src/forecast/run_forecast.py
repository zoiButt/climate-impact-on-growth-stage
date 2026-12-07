"""Phase 11: forecast mode orchestrator.

Normal mode (no flags):
  1. Fetch current forecast from Open-Meteo (5-day horizon)
  2. Build interim dataset matching ERA5-Land format
  3. Compute growth stage with GDD gap-fill
  4. Run frost_risk.build_cell_nights() (unchanged)
  5. Aggregate to districts
  6. Write CSVs to data/forecast/

Hindcast mode (--hindcast):
  For each lead time (1, 2, 3 days before the April 11 target):
  1. Fetch true forecast at that lead time (Previous Runs API: t2m, d2m, wind)
  2. Fetch snow depth separately (Historical Forecast API: near-analysis)
  3. Merge into interim dataset
  4. Run frost risk → comparison table

  Snow depth is NOT available as a true forecast on the Previous Runs API.
  Baseline C uses near-analysis snow from the Historical Forecast API.
  This is documented in the comparison output.

Run:
  python -m src.forecast.run_forecast             # current forecast
  python -m src.forecast.run_forecast --hindcast   # April 2025 hindcast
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


def run_forecast(cfg: dict) -> dict[str, Path]:
    """Run the current-forecast pipeline.

    Returns dict of output file paths.
    """
    from src.acquisition.forecast_openmeteo import fetch_forecast
    from src.preprocessing.forecast_preprocess import build_forecast_dataset, save_forecast_interim
    from src.features.growth_stage import compute_stage_with_forecast
    from src.models.frost_risk import build_cell_nights, aggregate_district_nights

    fcfg = cfg["forecast"]
    out_dir = project_path(fcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch forecast
    log.info("--- Fetching forecast ---")
    forecast_data = fetch_forecast(cfg)

    if not forecast_data:
        log.error("No forecast data received. Check API connectivity.")
        return {}

    # 2. Build interim dataset
    log.info("--- Building forecast interim dataset ---")
    forecast_ds = build_forecast_dataset(forecast_data, cfg)
    save_forecast_interim(forecast_ds, cfg)

    # 3. Compute growth stages with GDD gap-fill
    log.info("--- Computing growth stages ---")
    growth_df = compute_stage_with_forecast(forecast_ds, cfg, season=2025)

    # 4. Load cereal mask and phenology (fully into memory, close file)
    cereal_path = project_path(cfg["cereal_mask"]["output_cells"])
    if not cereal_path.exists():
        log.error("Cereal mask not found: %s. Run Phase 6 first.", cereal_path)
        return {}
    with xr.open_dataset(cereal_path) as _cereal:
        cereal_ds = _cereal.load()

    pheno_path = project_path(cfg["sentinel2"]["phenology_csv"])
    phenology_df = pd.read_csv(pheno_path) if pheno_path.exists() else None

    # 5. Run frost risk (unchanged function)
    log.info("--- Computing frost risk ---")
    cell_df = build_cell_nights(forecast_ds, growth_df, cereal_ds, phenology_df, cfg)

    if cell_df.empty:
        log.info("No frost nights in forecast window (likely out of season).")
        cell_path = out_dir / "forecast_risk_cell_night.csv"
        dist_path = out_dir / "forecast_risk_district_night.csv"
        cell_df.to_csv(cell_path, index=False)
        pd.DataFrame().to_csv(dist_path, index=False)
        log.info("Wrote empty forecast CSVs (dormant / no frost)")
        return {"cell_night": cell_path, "district_night": dist_path}

    # 6. Aggregate to districts
    log.info("--- Aggregating to districts ---")
    dist_df = aggregate_district_nights(cell_df)

    # 7. Write CSVs
    cell_path = out_dir / "forecast_risk_cell_night.csv"
    dist_path = out_dir / "forecast_risk_district_night.csv"
    cell_df.to_csv(cell_path, index=False)
    dist_df.to_csv(dist_path, index=False)
    log.info("Wrote %s (%d rows)", cell_path.name, len(cell_df))
    log.info("Wrote %s (%d rows)", dist_path.name, len(dist_df))

    # Write issue metadata
    issue_meta = out_dir / "forecast_meta.csv"
    meta_rows = []
    dates = sorted(cell_df["night_date"].unique())
    for d in dates:
        meta_rows.append({"night_date": d, "source": "Open-Meteo forecast",
                          "model": fcfg["model"]})
    pd.DataFrame(meta_rows).to_csv(issue_meta, index=False)

    return {"cell_night": cell_path, "district_night": dist_path}


def _merge_hindcast_with_snow(
    met_data: dict[tuple[float, float], pd.DataFrame],
    snow_data: dict[tuple[float, float], pd.DataFrame],
) -> dict[tuple[float, float], pd.DataFrame]:
    """Merge meteorological hindcast (Previous Runs) with snow (Historical Forecast).

    met_data has columns: time, temperature_2m, dew_point_2m, wind_speed_10m
    snow_data has columns: time, snow_depth

    Returns merged dict with all columns.
    """
    result = {}
    for coord, met_df in met_data.items():
        snow_df = snow_data.get(coord)
        if snow_df is not None and not snow_df.empty:
            merged = met_df.merge(snow_df[["time", "snow_depth"]], on="time", how="left")
        else:
            merged = met_df.copy()
            merged["snow_depth"] = 0.0  # no snow data → assume no snow (conservative)
        result[coord] = merged
    return result


def run_hindcast(cfg: dict) -> dict[str, Path]:
    """Run the hindcast pipeline for the April 2025 frost event.

    For each lead time, fetches the true forecast (Previous Runs API) for
    temperature, dew point, and wind, plus near-analysis snow depth from
    the Historical Forecast API (snow not available at lead times).
    """
    from src.acquisition.forecast_openmeteo import (
        fetch_hindcast, fetch_hindcast_snow,
    )
    from src.preprocessing.forecast_preprocess import build_forecast_dataset
    from src.features.growth_stage import compute_stage_with_forecast
    from src.models.frost_risk import build_cell_nights, aggregate_district_nights

    fcfg = cfg["forecast"]
    hcfg = fcfg["hindcast"]
    out_dir = project_path(fcfg["hindcast_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    lead_days_list = hcfg["lead_days"]
    target_start = hcfg["target_start"]
    target_end = hcfg["target_end"]
    target_night = hcfg["target_night"]

    # Load cereal mask fully into memory (close file before proceeding)
    cereal_path = project_path(cfg["cereal_mask"]["output_cells"])
    if not cereal_path.exists():
        log.error("Cereal mask not found: %s", cereal_path)
        return {}
    with xr.open_dataset(cereal_path) as _cereal:
        cereal_ds = _cereal.load()

    pheno_path = project_path(cfg["sentinel2"]["phenology_csv"])
    phenology_df = pd.read_csv(pheno_path) if pheno_path.exists() else None

    # Load ERA5-Land interim fully into memory (close file before proceeding)
    sc = season_config(2025)
    era5_path = project_path(sc["interim_file"])
    era5_ds = None
    if era5_path.exists():
        with xr.open_dataset(era5_path) as _era5:
            era5_ds = _era5.load()

    # Fetch snow depth once (shared across all lead times — it's near-analysis)
    log.info("=== Fetching snow depth (near-analysis, shared) ===")
    snow_data = fetch_hindcast_snow(target_start, target_end, cfg)

    comparison_rows = []

    for lead in lead_days_list:
        log.info("=== Hindcast: %d-day lead ===", lead)

        # 1. Fetch true forecast at this lead time
        met_data = fetch_hindcast(lead, target_start, target_end, cfg)
        if not met_data:
            log.warning("No hindcast data for %d-day lead", lead)
            continue

        # 2. Merge with snow
        forecast_data = _merge_hindcast_with_snow(met_data, snow_data)

        # 3. Build interim dataset
        forecast_ds = build_forecast_dataset(forecast_data, cfg)

        # Save per-lead interim
        lead_interim = out_dir / f"hindcast_lead{lead}d_interim.nc"
        forecast_ds.to_netcdf(lead_interim)

        # 4. Compute growth stages (use ERA5-Land + extend with forecast)
        growth_df = compute_stage_with_forecast(forecast_ds, cfg, season=2025)

        # 5. Run frost risk
        cell_df = build_cell_nights(forecast_ds, growth_df, cereal_ds, phenology_df, cfg)

        # 6. Write cell-night CSV
        cell_path = out_dir / f"hindcast_lead{lead}d_cell_night.csv"
        cell_df.to_csv(cell_path, index=False)
        log.info("Wrote %s (%d rows)", cell_path.name, len(cell_df))

        # 7. Extract comparison for target night
        target_cells = cell_df[cell_df["night_date"] == target_night]
        fc_min = float(target_cells["min_t2m_c"].min()) if not target_cells.empty else np.nan

        # ERA5-Land min on target night at station cell
        era5_min_at_station = np.nan
        if era5_ds is not None:
            stn = cfg["correction"]["stations"]["sivas"]
            era5_lats = era5_ds["latitude"].values
            era5_lons = era5_ds["longitude"].values
            i_stn = int(np.abs(era5_lats - stn["lat"]).argmin())
            j_stn = int(np.abs(era5_lons - stn["lon"]).argmin())

            utc_offset = cfg["risk_score"]["utc_offset_hours"]
            night_start_ts = pd.Timestamp(target_night) + pd.Timedelta(hours=18 - utc_offset)
            night_end_ts = pd.Timestamp(target_night) + pd.Timedelta(hours=24 + 9 - utc_offset)
            era5_times = pd.DatetimeIndex(era5_ds["time"].values)
            night_mask = (era5_times >= night_start_ts) & (era5_times < night_end_ts)
            if night_mask.any():
                era5_min_at_station = float(np.nanmin(
                    era5_ds["t2m_c"].values[night_mask, i_stn, j_stn]))

        # Forecast min at station cell
        fc_min_at_station = np.nan
        if not target_cells.empty:
            stn = cfg["correction"]["stations"]["sivas"]
            stn_lat_r = round(stn["lat"], 1)
            stn_lon_r = round(stn["lon"], 1)
            stn_cells = target_cells[
                (target_cells["lat"].round(1) == stn_lat_r) &
                (target_cells["lon"].round(1) == stn_lon_r)
            ]
            if not stn_cells.empty:
                fc_min_at_station = float(stn_cells["min_t2m_c"].min())

        comparison_rows.append({
            "lead_days": lead,
            "target_night": target_night,
            "forecast_source": "Previous Runs API (true forecast)",
            "snow_source": "Historical Forecast API (near-analysis)",
            "forecast_min_province_c": round(fc_min, 1) if not np.isnan(fc_min) else None,
            "forecast_min_station_cell_c": (
                round(fc_min_at_station, 1) if not np.isnan(fc_min_at_station) else None),
            "era5_min_station_cell_c": (
                round(era5_min_at_station, 1) if not np.isnan(era5_min_at_station) else None),
            "station_observed_c": hcfg["station_min_c"],
            "n_frost_cells": len(target_cells),
        })

        del forecast_ds

    # Write comparison table
    if comparison_rows:
        comp_df = pd.DataFrame(comparison_rows)
        comp_path = project_path(hcfg["comparison_file"])
        comp_path.parent.mkdir(parents=True, exist_ok=True)
        comp_df.to_csv(comp_path, index=False)
        log.info("Wrote hindcast comparison: %s", comp_path)

        # Print comparison
        log.info("")
        log.info("=" * 70)
        log.info("HINDCAST COMPARISON — target night %s", target_night)
        log.info("Station observed (WMO 17090): %.1f°C", hcfg["station_min_c"])
        log.info("ERA5-Land reanalysis:         %.1f°C", hcfg["era5_min_c"])
        log.info("")
        log.info("Temperature, dew point, wind: true forecast (Previous Runs API)")
        log.info("Snow depth: near-analysis (Historical Forecast API, stitched)")
        log.info("Baseline C snow insulation uses near-analysis snow, not forecast.")
        log.info("-" * 70)
        for _, r in comp_df.iterrows():
            log.info(
                "%d-day lead: station cell %s°C, province min %s°C, %d frost cells",
                r["lead_days"],
                r["forecast_min_station_cell_c"] or "N/A",
                r["forecast_min_province_c"] or "N/A",
                r["n_frost_cells"],
            )
        log.info("=" * 70)

        return {"comparison": comp_path}

    return {}


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hindcast", action="store_true",
                    help="Run April 2025 hindcast instead of current forecast")
    args = ap.parse_args()

    cfg = load_config()

    if args.hindcast:
        run_hindcast(cfg)
    else:
        run_forecast(cfg)


if __name__ == "__main__":
    main()
