"""Phase 11: convert Open-Meteo forecast JSON → xr.Dataset matching interim format.

Takes the dict[(lat,lon) → DataFrame] output from forecast_openmeteo.py and
builds an xarray Dataset with the same structure as the ERA5-Land interim file
(data/interim/era5land_sivas_2025_hourly.nc). This lets the existing
frost_risk.build_cell_nights() function run unchanged on forecast data.

Static layers (in_province, district, DEM) are loaded fully into memory
and the source files are closed before the forecast dataset is built.
This avoids lazy references that cause HDF errors on save.

Key assumptions (documented in config.yaml forecast.assumptions):
  - skt_c := t2m_c (no skin temperature in Open-Meteo; conservative)
  - snow_cover_pct = 100 if snow_depth > 0, else 0 (no fractional snow cover)
  - rh2m computed from t2m_c + d2m_c via Magnus formula
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xarray as xr

from src.config.settings import load_config, project_path

log = logging.getLogger(__name__)


def _compute_rh(t2m_c: np.ndarray, d2m_c: np.ndarray,
                magnus_a: float = 17.625, magnus_b: float = 243.04,
                max_clip: float = 100.0) -> np.ndarray:
    """Relative humidity from temperature and dew point (Magnus formula)."""
    rh = 100.0 * np.exp(magnus_a * d2m_c / (magnus_b + d2m_c)) / \
         np.exp(magnus_a * t2m_c / (magnus_b + t2m_c))
    return np.clip(rh, 0.0, max_clip)


def _load_static_layers(cfg: dict) -> dict:
    """Load grid coordinates and static layers fully into memory.

    Opens the reference interim file read-only, copies all needed arrays
    into plain numpy arrays, and closes the file before returning.
    Returns a dict with keys: lats, lons, in_province, district, dem_mean.
    """
    ref_path = project_path(cfg["preprocessing"]["output_file"])

    static = {}
    with xr.open_dataset(ref_path) as ref_ds:
        static["lats"] = ref_ds["latitude"].values.copy()
        static["lons"] = ref_ds["longitude"].values.copy()

        if "in_province" in ref_ds:
            static["in_province"] = ref_ds["in_province"].values.copy()
        if "district" in ref_ds:
            static["district"] = ref_ds["district"].values.copy()
            static["district_attrs"] = dict(ref_ds["district"].attrs)

    # DEM from separate file
    dem_path = project_path(cfg["preprocessing"]["dem_file"])
    if dem_path.exists():
        with xr.open_dataset(dem_path) as dem_ds:
            if "dem_mean" in dem_ds:
                static["dem_mean"] = dem_ds["dem_mean"].values.copy()

    return static


def build_forecast_dataset(
    forecast_data: dict[tuple[float, float], pd.DataFrame],
    cfg: dict,
) -> xr.Dataset:
    """Convert Open-Meteo forecast data to an xr.Dataset matching interim format.

    Parameters
    ----------
    forecast_data : dict mapping (lat, lon) → DataFrame with columns
        [time, temperature_2m, dew_point_2m, wind_speed_10m, snow_depth]
    cfg : project config

    Returns
    -------
    xr.Dataset with dimensions (time, latitude, longitude) and variables
    matching the interim format: t2m_c, d2m_c, skt_c, ws10, snow_depth_cm,
    snow_cover_pct, rh2m, plus static layers fully in memory (no lazy refs).
    """
    fcfg = cfg["forecast"]
    var_map = fcfg["variables"]

    # Load static layers fully into memory (source files closed after this)
    static = _load_static_layers(cfg)
    ref_lats = static["lats"]
    ref_lons = static["lons"]
    n_lat = len(ref_lats)
    n_lon = len(ref_lons)

    # Build coordinate lookup for nearest-neighbour matching
    lat_to_idx = {round(float(lat), 2): i for i, lat in enumerate(ref_lats)}
    lon_to_idx = {round(float(lon), 2): i for i, lon in enumerate(ref_lons)}

    # Determine time dimension from forecast data
    all_times = set()
    for df in forecast_data.values():
        all_times.update(df["time"].values)
    times = np.array(sorted(all_times))
    n_time = len(times)
    time_to_idx = {t: i for i, t in enumerate(times)}

    if n_time == 0:
        raise ValueError("No time steps in forecast data")

    log.info("Forecast dataset: %d times, %d×%d grid, %d source points",
             n_time, n_lat, n_lon, len(forecast_data))

    # Initialize output arrays with NaN
    t2m_c = np.full((n_time, n_lat, n_lon), np.nan)
    d2m_c = np.full((n_time, n_lat, n_lon), np.nan)
    ws10 = np.full((n_time, n_lat, n_lon), np.nan)
    snow_depth_cm = np.full((n_time, n_lat, n_lon), np.nan)

    # Fill from forecast data
    n_matched = 0
    for (lat, lon), df in forecast_data.items():
        # Nearest-neighbour match to ERA5-Land grid
        lat_r = round(lat, 1)
        lon_r = round(lon, 1)
        i = lat_to_idx.get(round(lat_r, 2))
        j = lon_to_idx.get(round(lon_r, 2))
        if i is None or j is None:
            # Try nearest within tolerance
            lat_diffs = np.abs(ref_lats - lat)
            lon_diffs = np.abs(ref_lons - lon)
            if lat_diffs.min() > 0.15 or lon_diffs.min() > 0.15:
                continue
            i = int(lat_diffs.argmin())
            j = int(lon_diffs.argmin())

        n_matched += 1
        for _, row in df.iterrows():
            ti = time_to_idx.get(row["time"])
            if ti is None:
                continue

            # temperature_2m → t2m_c (already °C, factor 1.0)
            if pd.notna(row.get("temperature_2m")):
                t2m_c[ti, i, j] = float(row["temperature_2m"])

            # dew_point_2m → d2m_c (already °C)
            if pd.notna(row.get("dew_point_2m")):
                d2m_c[ti, i, j] = float(row["dew_point_2m"])

            # wind_speed_10m → ws10 (km/h → m/s)
            wind_factor = var_map["wind_speed_10m"]["factor"]
            if pd.notna(row.get("wind_speed_10m")):
                ws10[ti, i, j] = float(row["wind_speed_10m"]) * wind_factor

            # snow_depth → snow_depth_cm (m → cm)
            snow_factor = var_map["snow_depth"]["factor"]
            if pd.notna(row.get("snow_depth")):
                snow_depth_cm[ti, i, j] = float(row["snow_depth"]) * snow_factor

    log.info("Matched %d / %d forecast points to ERA5-Land grid", n_matched, len(forecast_data))

    # Derived variables
    # skt_c := t2m_c (ASSUMPTION: conservative, understates frost)
    skt_c = t2m_c.copy()

    # snow_cover_pct: 100 if snow_depth > 0, else 0 (ASSUMPTION)
    snow_cover_pct = np.where(np.isnan(snow_depth_cm), np.nan,
                               np.where(snow_depth_cm > 0, 100.0, 0.0))

    # rh2m from Magnus formula
    rhcfg = cfg["preprocessing"]["relative_humidity"]
    rh2m = _compute_rh(t2m_c, d2m_c,
                       rhcfg["magnus_a"], rhcfg["magnus_b"],
                       rhcfg["max_clip"])

    # Build dataset — all data is in-memory numpy arrays, no lazy refs
    ds = xr.Dataset(
        {
            "t2m_c": (["time", "latitude", "longitude"], t2m_c,
                      {"units": "degC", "long_name": "2 m temperature"}),
            "d2m_c": (["time", "latitude", "longitude"], d2m_c,
                      {"units": "degC", "long_name": "2 m dew point temperature"}),
            "skt_c": (["time", "latitude", "longitude"], skt_c,
                      {"units": "degC", "long_name": "skin temperature (= t2m_c, ASSUMPTION)"}),
            "ws10": (["time", "latitude", "longitude"], ws10,
                     {"units": "m s-1", "long_name": "10 m wind speed"}),
            "snow_depth_cm": (["time", "latitude", "longitude"], snow_depth_cm,
                              {"units": "cm", "long_name": "snow depth"}),
            "snow_cover_pct": (["time", "latitude", "longitude"], snow_cover_pct,
                               {"units": "%", "long_name": "snow cover (100 if depth>0, ASSUMPTION)"}),
            "rh2m": (["time", "latitude", "longitude"], rh2m,
                     {"units": "%", "long_name": "2 m relative humidity (Magnus)"}),
        },
        coords={
            "time": times,
            "latitude": ref_lats,
            "longitude": ref_lons,
        },
    )

    # Add static layers from in-memory copies (no lazy references)
    if "in_province" in static:
        ds["in_province"] = (["latitude", "longitude"], static["in_province"])
    if "district" in static:
        ds["district"] = (["latitude", "longitude"], static["district"],
                          static.get("district_attrs", {}))
    if "dem_mean" in static:
        ds["dem_mean"] = (["latitude", "longitude"], static["dem_mean"])

    ds.attrs["source"] = f"Open-Meteo {fcfg['model']}"
    ds.attrs["assumptions"] = (
        "skt_c := t2m_c; snow_cover_pct := 100 if snow_depth>0 else 0; "
        "no ML bias correction"
    )

    return ds


def save_forecast_interim(ds: xr.Dataset, cfg: dict) -> str:
    """Save forecast dataset to NetCDF under data/forecast/.

    Returns the output file path.
    """
    out_path = project_path(cfg["forecast"]["forecast_interim"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_path)
    log.info("Wrote forecast interim: %s", out_path)
    return str(out_path)
