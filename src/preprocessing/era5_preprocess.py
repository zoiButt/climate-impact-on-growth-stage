"""Phase 4: unit conversion and derived variables from raw ERA5-Land data.

Reads the 5 monthly raw NetCDF files, converts units, derives wind speed/direction,
relative humidity, and precipitation in mm, attaches static layers (province mask,
district assignment, DEM), and writes a single consolidated interim file.

Produces:
  data/interim/era5land_sivas_2025_hourly.nc

Run:  python -m src.preprocessing.era5_preprocess [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.acquisition import manifest
from src.config.settings import load_config, project_path, season_config
from src.preprocessing.era5_inspect import open_raw
from src.preprocessing.grid_districts import assign_cells, load_boundaries

log = logging.getLogger(__name__)

EXPECTED_HOURS = (28 + 31 + 30 + 31 + 30) * 24  # Feb-Jun 2025 = 3600


# ------------------------------------------------------------------
# Pure computation functions (no I/O, unit-testable)
# ------------------------------------------------------------------

def convert_kelvin_to_celsius(da: xr.DataArray, offset: float) -> xr.DataArray:
    """Convert a DataArray from Kelvin to degrees Celsius."""
    result = da - offset
    result.attrs = {"units": "degC", "long_name": f"{da.name} ({da.attrs.get('units', 'K')} -> degC)"}
    return result


def compute_wind_speed(u: xr.DataArray, v: xr.DataArray) -> xr.DataArray:
    """10 m wind speed from u and v components."""
    ws = np.sqrt(u ** 2 + v ** 2)
    ws.attrs = {"units": "m s-1", "long_name": "10 m wind speed"}
    return ws


def compute_wind_direction(u: xr.DataArray, v: xr.DataArray,
                           calm_threshold: float) -> xr.DataArray:
    """Meteorological wind direction (direction FROM which wind blows).

    Convention: 0/360 = from north, 90 = from east, 180 = from south, 270 = from west.
    Set to NaN when wind speed <= calm_threshold.
    """
    wdir = (270.0 - np.rad2deg(np.arctan2(v, u))) % 360.0
    ws = np.sqrt(u ** 2 + v ** 2)
    wdir = wdir.where(ws > calm_threshold)
    wdir.attrs = {"units": "deg", "long_name": "10 m wind direction (meteorological, FROM)"}
    return wdir


def compute_relative_humidity(t2m_c: xr.DataArray, d2m_c: xr.DataArray,
                              a: float, b: float, max_clip: float,
                              citation: str) -> tuple[xr.DataArray, int]:
    """Relative humidity from 2 m temperature and dewpoint (both in degC).

    Uses the Magnus formula (Alduchov & Eskridge, 1996):
        RH = 100 * exp(a * Td / (b + Td)) / exp(a * T / (b + T))

    Returns (rh DataArray clipped to max_clip, count of clipped values).
    """
    rh = 100.0 * np.exp(a * d2m_c / (b + d2m_c)) / np.exp(a * t2m_c / (b + t2m_c))
    n_clipped = int((rh > max_clip).sum())
    rh = rh.clip(max=max_clip)
    rh.attrs = {
        "units": "%",
        "long_name": "2 m relative humidity",
        "formula": "Magnus (Alduchov & Eskridge, 1996)",
        "magnus_a": a,
        "magnus_b": b,
        "citation": citation,
    }
    return rh, n_clipped


def convert_precipitation(tp: xr.DataArray, factor: float,
                          neg_threshold: float) -> tuple[xr.DataArray, int]:
    """Convert precipitation from m to mm/h, handling tiny negatives.

    Values in (neg_threshold, 0) are clipped to 0. Values <= neg_threshold
    cause a ValueError.
    """
    bad = tp.values < neg_threshold
    if bad.any():
        worst = float(tp.values[bad].min())
        raise ValueError(
            f"Precipitation has {int(bad.sum())} values below {neg_threshold} m "
            f"(worst: {worst:.2e} m). This exceeds the numerical noise threshold."
        )
    n_clipped = int(((tp.values > neg_threshold) & (tp.values < 0)).sum())
    tp_clean = tp.clip(min=0.0)
    tp_mm = tp_clean * factor
    tp_mm.attrs = {"units": "mm h-1", "long_name": "Hourly precipitation"}
    return tp_mm, n_clipped


# ------------------------------------------------------------------
# Orchestrator
# ------------------------------------------------------------------

def preprocess(overwrite: bool = False, season: int = 2025) -> Path:
    cfg = load_config()
    pcfg = cfg["preprocessing"]
    sc = season_config(season)
    dest = project_path(sc["interim_file"])

    if dest.exists() and not overwrite:
        log.info("%s already exists (use --overwrite to replace)", dest)
        return dest

    # 1. Load raw data
    ds = open_raw(season=season)
    n_hours = ds.sizes["time"]
    expected = sc["expected_pilot_hours"]
    if n_hours != expected:
        raise ValueError(
            f"Expected {expected} hours (Feb-Jun {season}), got {n_hours}. "
            "Check that all 5 monthly files are downloaded."
        )
    log.info("Loaded %d hours, grid %d x %d",
             n_hours, ds.sizes["latitude"], ds.sizes["longitude"])

    # 2. Temperature conversions
    offset = pcfg["kelvin_offset"]
    suffix = pcfg["celsius_suffix"]
    for var in pcfg["temperature_vars"]:
        ds[f"{var}{suffix}"] = convert_kelvin_to_celsius(ds[var], offset)
    log.info("Converted %s to degC", pcfg["temperature_vars"])

    # 3. Wind speed and direction
    wcfg = pcfg["wind"]
    ds[wcfg["speed_var"]] = compute_wind_speed(ds[wcfg["u_var"]], ds[wcfg["v_var"]])
    ds[wcfg["dir_var"]] = compute_wind_direction(
        ds[wcfg["u_var"]], ds[wcfg["v_var"]], wcfg["calm_threshold"])
    log.info("Derived %s and %s", wcfg["speed_var"], wcfg["dir_var"])

    # 4. Relative humidity
    rhcfg = pcfg["relative_humidity"]
    rh, rh_clipped = compute_relative_humidity(
        ds["t2m_c"], ds["d2m_c"],
        rhcfg["magnus_a"], rhcfg["magnus_b"], rhcfg["max_clip"],
        rhcfg["citation"],
    )
    ds[rhcfg["derived_var"]] = rh
    log.info("Derived %s (clipped %d values to %.0f%%)",
             rhcfg["derived_var"], rh_clipped, rhcfg["max_clip"])

    # 5. Precipitation
    pcfg_p = pcfg["precipitation"]
    tp_mm, tp_clipped = convert_precipitation(
        ds[pcfg_p["raw_var"]], float(pcfg_p["factor"]),
        float(pcfg_p["neg_clip_threshold"]))
    ds[pcfg_p["derived_var"]] = tp_mm
    log.info("Derived %s (clipped %d tiny negatives to 0)",
             pcfg_p["derived_var"], tp_clipped)

    # 6. Snow variables (physical snow depth, NOT water equivalent)
    scfg = pcfg["snow"]
    snow_dir = project_path(sc["snow_raw_dir"])
    snow_files = sorted(snow_dir.glob("era5land_snow_sivas_*.nc"))
    if snow_files:
        snow_parts = [xr.open_dataset(f).load() for f in snow_files]
        snow_ds = xr.concat(snow_parts, dim="time").sortby("time")
        # Snow depth: m -> cm, clip tiny negatives to 0
        sd = snow_ds[scfg["depth_raw_var"]].clip(min=0.0) * float(scfg["depth_factor"])
        sd.attrs = {"units": scfg["depth_units"], "long_name": "Snow depth (physical thickness, not water equivalent)",
                    "ee_band": "snow_depth"}
        ds[scfg["depth_derived_var"]] = sd
        # Snow cover: already in %, just copy with attrs
        sc = snow_ds[scfg["cover_raw_var"]] * float(scfg["cover_factor"])
        sc.attrs = {"units": scfg["cover_units"], "long_name": "Snow cover fraction",
                    "ee_band": "snow_cover"}
        ds[scfg["cover_derived_var"]] = sc
        # Keep raw (renamed to avoid confusion with ECMWF CDS "sd" = water equivalent)
        raw_sd = snow_ds[scfg["depth_raw_var"]]
        raw_sd.attrs["long_name"] = "Snow depth (physical thickness, m)"
        ds[scfg["depth_interim_var"]] = raw_sd
        raw_sc = snow_ds[scfg["cover_raw_var"]]
        raw_sc.attrs["long_name"] = "Snow cover (%)"
        ds[scfg["cover_interim_var"]] = raw_sc
        log.info("Added snow variables from %d files (%s, %s)",
                 len(snow_files), scfg["depth_derived_var"], scfg["cover_derived_var"])
    else:
        raise FileNotFoundError(
            f"No snow files found in {snow_dir}\n"
            f"Run:  python -m src.acquisition.era5_land_snow --project <ID> --season {season}"
        )

    # 7. Local time coordinate
    local_tz = cfg["time"]["local_tz"]
    ds = ds.assign_coords(
        time_local=("time", pd.DatetimeIndex(ds.time.values) + pd.Timedelta(hours=3))
    )
    ds["time_local"].attrs = {"timezone": local_tz, "note": "UTC+3 (fixed since 2016)"}
    log.info("Added time_local (%s)", local_tz)

    # 7. Static layers: grid-district assignment
    province_gdf, districts_gdf = load_boundaries()
    grid = assign_cells(ds, districts_gdf, province_gdf)
    ds["in_province"] = grid["in_province"]
    ds["overlap_fraction"] = grid["overlap_fraction"]
    ds["district"] = grid["district"]
    log.info("Attached province/district assignment (%d province cells)",
             int(grid["in_province"].sum()))

    # 8. Static layers: DEM
    dem_path = project_path(pcfg["dem_file"])
    if dem_path.exists():
        dem = xr.open_dataset(dem_path).load()
        for var in ["dem_mean", "dem_min", "dem_max"]:
            ds[var] = dem[var]
        dem.close()
        log.info("Attached DEM layers from %s", dem_path.name)
    else:
        log.warning("DEM file not found (%s), skipping", dem_path)

    # 9. Write atomically
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp)
    tmp.rename(dest)
    log.info("Wrote %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)

    # 10. Manifest entry
    manifest.record(
        dest,
        source="ERA5-Land preprocessed (Phase 4)",
        variables=list(ds.data_vars),
        time_range=f"{ds.time.values[0]} to {ds.time.values[-1]}",
        grid_shape=[ds.sizes["latitude"], ds.sizes["longitude"]],
        rh_clipped_to_100=rh_clipped,
        precip_tiny_neg_clipped=tp_clipped,
    )

    return dest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--season", type=int, default=2025, help="Spring year (default 2025)")
    args = ap.parse_args()
    preprocess(overwrite=args.overwrite, season=args.season)
