"""Extract ERA5-Land hourly data at station cells and compute night features.

For each configured correction station:
  - Training years (e.g. 2011–2024 excl 2016): fetch hourly from Earth Engine
  - Holdout years (2016, 2025): extract from existing interim NetCDF files
  - Radiation (all years): always from Earth Engine (not in interim files)

After extraction, computes per-night features using the correct Europe/Istanbul
timezone for night window assignment.

Run:
    python -m src.acquisition.era5_station_ee --project <GCP_PROJECT_ID>
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.acquisition.manifest import record as manifest_record
from src.config.settings import load_config, project_path, season_config
from src.correction.station_data import assign_night_date, _night_hours_in_window

log = logging.getLogger(__name__)

TZ_LOCAL = "Europe/Istanbul"


# ---------- helpers ----------

def _rh_from_t_d(t2m_c: float, d2m_c: float) -> float:
    """Magnus formula: approximate RH (%) from t2m and d2m in Celsius."""
    b, c = 17.625, 243.04
    rh = 100.0 * np.exp((b * d2m_c) / (c + d2m_c) - (b * t2m_c) / (c + t2m_c))
    return float(np.clip(rh, 0.0, 100.0))


def _ws_from_uv(u: float, v: float) -> float:
    return float(np.sqrt(u**2 + v**2))


# ---------- EE extraction ----------

def _fetch_ee_hourly(project: str, lat: float, lon: float,
                     year: int, months: list[int],
                     bands: list[str]) -> pd.DataFrame:
    """Fetch hourly ERA5-Land data from EE at a single point."""
    import ee
    ee.Initialize(project=project)

    start_dt = datetime(year, months[0], 1)
    if months[-1] == 12:
        end_dt = datetime(year + 1, 1, 1)
    else:
        end_dt = datetime(year, months[-1] + 1, 1)

    coll = "ECMWF/ERA5_LAND/HOURLY"
    ic = ee.ImageCollection(coll).filterDate(
        start_dt.strftime("%Y-%m-%d"),
        end_dt.strftime("%Y-%m-%d"),
    ).select(bands)

    point = ee.Geometry.Point(lon, lat)

    # Extract time series at point
    def _extract(img):
        vals = img.reduceRegion(
            reducer=ee.Reducer.first(),
            geometry=point,
            scale=11132,  # ~0.1 deg at equator
        )
        return ee.Feature(None, vals).set("system:time_start", img.get("system:time_start"))

    fc = ic.map(_extract)
    info = fc.getInfo()
    if not info or not info.get("features"):
        log.warning("No EE data for (%.4f, %.4f) year %d", lat, lon, year)
        return pd.DataFrame()

    rows = []
    for f in info["features"]:
        props = f["properties"]
        ts = pd.Timestamp(props.pop("system:time_start"), unit="ms", tz="UTC")
        props["time"] = ts
        rows.append(props)

    df = pd.DataFrame(rows).set_index("time").sort_index()
    log.info("EE: fetched %d hours at (%.4f, %.4f) for %d", len(df), lat, lon, year)
    return df


def _fetch_ee_radiation(project: str, lat: float, lon: float,
                        year: int, months: list[int]) -> pd.Series:
    """Fetch only radiation from EE (for holdout years where other vars come from interim)."""
    band = "surface_net_thermal_radiation_hourly"
    df = _fetch_ee_hourly(project, lat, lon, year, months, [band])
    if df.empty:
        return pd.Series(dtype=float, name=band)
    return df[band]


# ---------- Interim file extraction ----------

def _extract_from_interim(lat: float, lon: float, year: int,
                          months: list[int]) -> pd.DataFrame:
    """Extract hourly data for a station cell from an existing interim NetCDF."""
    sc = season_config(year)
    interim_path = project_path(sc["interim_file"])
    if not interim_path.exists():
        raise FileNotFoundError(
            f"Interim file not found: {interim_path}\n"
            f"Run preprocessing for season {year} first."
        )

    ds = xr.open_dataset(interim_path)

    # Find nearest cell
    lat_idx = abs(ds.latitude - lat).argmin().item()
    lon_idx = abs(ds.longitude - lon).argmin().item()
    actual_lat = float(ds.latitude[lat_idx])
    actual_lon = float(ds.longitude[lon_idx])
    dist_deg = np.sqrt((actual_lat - lat)**2 + (actual_lon - lon)**2)
    if dist_deg > 0.15:
        raise ValueError(
            f"Nearest cell ({actual_lat}, {actual_lon}) is {dist_deg:.3f}° "
            f"from station ({lat}, {lon}) — too far"
        )
    log.info("Station (%.4f, %.4f) → cell (%.1f, %.1f), dist %.3f°",
             lat, lon, actual_lat, actual_lon, dist_deg)

    cell = ds.isel(latitude=lat_idx, longitude=lon_idx)
    df = cell.to_dataframe().reset_index()

    # Filter to spring months
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df[df["time"].dt.month.isin(months)].copy()
    df = df.set_index("time").sort_index()

    # Select the variables we need (use preprocessed names)
    keep = {}
    for col in ["t2m_c", "skt_c", "d2m_c", "u10", "v10", "ws10", "rh2m",
                "snow_depth_cm", "snow_cover_pct", "dem_mean"]:
        if col in df.columns:
            keep[col] = df[col]

    result = pd.DataFrame(keep)
    log.info("Interim: extracted %d hours from %s", len(result), interim_path.name)
    return result


# ---------- Night feature computation ----------

def compute_night_features(
    hourly_df: pd.DataFrame,
    start_local: int = 18,
    end_local: int = 9,
    min_hours: int = 12,
) -> pd.DataFrame:
    """Compute per-night ERA5-Land features from hourly data at a station cell.

    Parameters
    ----------
    hourly_df : DataFrame with UTC DatetimeIndex and columns:
        t2m_c, skt_c, d2m_c, u10, v10 (or ws10), rh2m, snow_depth_cm,
        dem_mean, and optionally net_thermal_rad_jm2
    start_local, end_local : night window in local hours
    min_hours : minimum ERA5 hours required per night

    Returns
    -------
    DataFrame with one row per night, columns matching config features list.
    """
    if hourly_df.empty:
        return pd.DataFrame()

    df = hourly_df.copy()
    df.index = pd.to_datetime(df.index, utc=True)

    # Convert to local time
    df["time_local"] = df.index.tz_convert(TZ_LOCAL)
    df["night_date"] = df["time_local"].apply(
        lambda t: assign_night_date(t, start_local, end_local)
    )

    # Drop hours outside night window
    df = df.dropna(subset=["night_date"])
    if df.empty:
        return pd.DataFrame()

    # Compute wind speed if not present
    if "ws10" not in df.columns and "u10" in df.columns and "v10" in df.columns:
        df["ws10"] = np.sqrt(df["u10"]**2 + df["v10"]**2)

    # Compute RH if not present
    if "rh2m" not in df.columns and "t2m_c" in df.columns and "d2m_c" in df.columns:
        df["rh2m"] = df.apply(
            lambda r: _rh_from_t_d(r["t2m_c"], r["d2m_c"]), axis=1
        )

    expected = _night_hours_in_window(start_local, end_local)
    records = []

    for night_dt, grp in df.groupby("night_date"):
        if len(grp) < min_hours:
            continue

        # t2m minimum and its hour
        t2m_min_idx = grp["t2m_c"].idxmin()
        t2m_min_row = grp.loc[t2m_min_idx]

        rec = {
            "night_date": night_dt.date(),
            "t2m_min_c": float(grp["t2m_c"].min()),
            "hour_of_min": int(t2m_min_row["time_local"].hour),
            "doy": int(night_dt.timetuple().tm_yday),
            "n_era5_hours": len(grp),
            "expected_hours": expected,
        }

        # skt minimum
        if "skt_c" in grp.columns:
            rec["skt_min_c"] = float(grp["skt_c"].min())

        # d2m minimum
        if "d2m_c" in grp.columns:
            rec["d2m_min_c"] = float(grp["d2m_c"].min())

        # Wind speed stats
        if "ws10" in grp.columns:
            rec["ws10_mean"] = float(grp["ws10"].mean())
            rec["ws10_min"] = float(grp["ws10"].min())

        # Snow at t2m_min hour
        if "snow_depth_cm" in grp.columns:
            rec["snow_depth_cm"] = float(t2m_min_row["snow_depth_cm"])

        # RH at t2m_min hour
        if "rh2m" in grp.columns:
            rec["rh2m_at_min"] = float(t2m_min_row["rh2m"])

        # t2m–d2m spread at min hour
        if "t2m_c" in grp.columns and "d2m_c" in grp.columns:
            rec["t2m_d2m_spread"] = float(
                t2m_min_row["t2m_c"] - t2m_min_row["d2m_c"]
            )

        # Net thermal radiation (mean over night, convert J/m² to W/m²)
        if "net_thermal_rad_jm2" in grp.columns:
            valid_rad = grp["net_thermal_rad_jm2"].dropna()
            if len(valid_rad) > 0:
                rec["net_thermal_rad_wm2"] = float(valid_rad.mean() / 3600.0)

        # DEM (static, same for all hours)
        if "dem_mean" in grp.columns:
            rec["dem_mean"] = float(t2m_min_row["dem_mean"])

        records.append(rec)

    result = pd.DataFrame(records)
    if not result.empty:
        result["night_date"] = pd.to_datetime(result["night_date"])
    return result


# ---------- Main pipeline ----------

def run(project: str, overwrite: bool = False) -> dict[str, Path]:
    """Extract ERA5-Land at station cells + compute night features for all years."""
    cfg = load_config()
    ccfg = cfg["correction"]
    external_dir = project_path(cfg["paths"]["external"])
    night_cfg = ccfg["night_window"]
    start_local = night_cfg["start_local"]
    end_local = night_cfg["end_local"]
    min_hours = night_cfg["min_station_hours"]
    months = ccfg["spring_months"]

    training_years = ccfg["training_years"]
    holdout_years = ccfg["holdout_years"]
    all_years = sorted(set(training_years + holdout_years))

    # EE band names for the variables we need
    ee_bands = ccfg["era5_variables"]

    # Map from EE band name to our short name (for EE-fetched data)
    ee_to_short = {
        "temperature_2m": "t2m_c",          # EE is in K, we convert
        "skin_temperature": "skt_c",
        "dewpoint_temperature_2m": "d2m_c",
        "u_component_of_wind_10m": "u10",
        "v_component_of_wind_10m": "v10",
        "snow_depth": "snow_depth_cm",       # EE is in m, we convert
        "snow_cover": "snow_cover_pct",      # EE is 0-100
        "surface_net_thermal_radiation_hourly": "net_thermal_rad_jm2",
    }

    outputs = {}

    for skey, scfg in ccfg["stations"].items():
        lat, lon = scfg["lat"], scfg["lon"]
        wmo = scfg["wmo"]
        station_name = scfg["name"]

        out_path = external_dir / f"era5_station_nights_{wmo}.csv"
        if out_path.exists() and not overwrite:
            log.info("Already exists: %s (use --overwrite)", out_path)
            outputs[skey] = out_path
            continue

        all_night_features = []

        for year in all_years:
            log.info("--- %s (%s), year %d ---", skey, wmo, year)

            if year in holdout_years:
                # Extract from interim files + radiation from EE
                try:
                    hourly_interim = _extract_from_interim(lat, lon, year, months)
                except FileNotFoundError as e:
                    log.warning("Skipping %d: %s", year, e)
                    continue

                # Fetch radiation from EE
                try:
                    rad_series = _fetch_ee_radiation(project, lat, lon, year, months)
                    if not rad_series.empty:
                        hourly_interim["net_thermal_rad_jm2"] = rad_series
                        log.info("Radiation: %d values, mean %.0f J/m²",
                                 rad_series.notna().sum(), rad_series.mean())
                    else:
                        log.warning("No radiation data for %d", year)
                except Exception as e:
                    log.warning("Could not fetch radiation for %d: %s", year, e)

                hourly = hourly_interim

            else:
                # Training year: fetch everything from EE
                raw_df = _fetch_ee_hourly(project, lat, lon, year, months, ee_bands)
                if raw_df.empty:
                    continue

                # Rename and convert units
                hourly = pd.DataFrame(index=raw_df.index)
                for ee_band, short in ee_to_short.items():
                    if ee_band not in raw_df.columns:
                        continue
                    vals = raw_df[ee_band]
                    if short in ("t2m_c", "skt_c", "d2m_c"):
                        vals = vals - 273.15  # K → °C
                    elif short == "snow_depth_cm":
                        vals = vals * 100.0   # m → cm
                    hourly[short] = vals

                # DEM: use static value from config (station elevation)
                hourly["dem_mean"] = scfg["elev_m"]

            # Compute night features
            night_df = compute_night_features(
                hourly, start_local, end_local, min_hours
            )
            if night_df.empty:
                log.warning("No valid nights for %s year %d", skey, year)
                continue

            night_df["year"] = year
            night_df["wmo"] = wmo
            all_night_features.append(night_df)
            log.info("  → %d nights with features", len(night_df))

        if not all_night_features:
            log.warning("No ERA5 night features for station %s", skey)
            continue

        combined = pd.concat(all_night_features, ignore_index=True)

        # Radiation sanity check
        if "net_thermal_rad_wm2" in combined.columns:
            rad = combined["net_thermal_rad_wm2"].dropna()
            if len(rad) > 0:
                log.info("Radiation sanity check (W/m²): mean=%.1f, min=%.1f, max=%.1f",
                         rad.mean(), rad.min(), rad.max())
                if rad.mean() > 0:
                    log.warning("Mean net thermal radiation is POSITIVE (%.1f W/m²) — "
                                "expected negative for nighttime. Check units.", rad.mean())

        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_path, index=False)
        manifest_record(
            out_path,
            source=f"ERA5-Land at WMO {wmo} ({station_name})",
            wmo_id=wmo,
            years=str(all_years),
            n_nights=len(combined),
            features=str(list(combined.columns)),
        )
        log.info("Saved %s: %d nights", out_path, len(combined))
        outputs[skey] = out_path

    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", required=True, help="GCP project ID for Earth Engine")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    result = run(project=args.project, overwrite=args.overwrite)
    for name, path in result.items():
        print(f"  {name}: {path}")
