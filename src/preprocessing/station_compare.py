"""Compare ERA5-Land hourly 2 m temperature against Sivas WMO 17090 (meteostat).

WMO 17090 is the Sivas Nuri Demirag Airport station (ICAO LTAR).  Meteostat and
NOAA ISD both list its coordinates as (39.75 N, 37.017 E, 1285 m), which are
incorrect city-centre coordinates.  Hourly data come via ISD-Lite and METAR —
both airport feeds.  The true airport location is 39.8138 N, 36.9035 E, 1597 m
(OurAirports, sourced from Turkish AIP; Wikipedia gives 1592 m / 5222 ft).

The ERA5-Land cell is selected using the TRUE airport coordinates so the
comparison is physically meaningful.  If the GLO-30 DEM file exists, the
report includes the DEM-derived mean elevation of that cell (note: this
approximates but is not ERA5-Land's model orography).

Meteostat has only this one station for Sivas; there is no separate
city-centre record.

Produces:
  data/external/sivas_wmo17090_hourly_apr2025.csv  station hourly data
  outputs/figures/era5_vs_station_hourly.png       overlay chart
  outputs/reports/station_comparison.json           stats summary

Run:  python -m src.preprocessing.station_compare
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from meteostat import hourly as meteostat_hourly

from src.acquisition.manifest import record as manifest_record
from src.config.settings import load_config, project_path, season_config

log = logging.getLogger(__name__)

# WMO 17090 — Sivas Nuri Demirag Airport (ICAO LTAR)
STATION_WMO = "17090"

# TRUE airport coordinates (OurAirports, sourced from Turkish AIP)
AIRPORT_LAT = 39.8138
AIRPORT_LON = 36.9035
AIRPORT_ELEV = 1597       # metres; OurAirports 5239 ft = 1596.8 m (AIP Turkey)
AIRPORT_ELEV_SOURCE = "OurAirports (CC0, sourced from AIP Turkey): 5239 ft = 1597 m"
# Cross-check: Wikipedia (citing AIP Turkey) gives 5222 ft = 1592 m.

# NOAA ISD / meteostat coordinates (incorrect, city-centre)
ISD_LAT = 39.75
ISD_LON = 37.0167
ISD_ELEV = 1285

K0 = 273.15


# ------------------------------------------------------------------
# 1. Fetch hourly station data
# ------------------------------------------------------------------

def fetch_station_hourly(start: datetime, end: datetime) -> pd.DataFrame:
    """Return hourly meteostat data for WMO 17090."""
    ts = meteostat_hourly(STATION_WMO, start=start, end=end)
    df = ts.fetch()
    if df.empty:
        raise RuntimeError(
            f"Meteostat returned no hourly data for WMO {STATION_WMO} "
            f"({start} to {end})."
        )
    log.info("Fetched %d hourly rows from meteostat for WMO %s "
             "(providers: %s)", len(df), STATION_WMO, ts.providers)
    return df


def save_station_csv(df: pd.DataFrame, out_path: Path) -> Path:
    """Save station DataFrame to CSV and log a manifest entry."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)
    manifest_record(
        out_path,
        source=f"meteostat hourly, WMO {STATION_WMO} (Sivas Nuri Demirag Airport, LTAR)",
        wmo_id=STATION_WMO,
        airport_lat=AIRPORT_LAT,
        airport_lon=AIRPORT_LON,
        airport_elev_m=AIRPORT_ELEV,
        airport_elev_source=AIRPORT_ELEV_SOURCE,
        isd_lat=ISD_LAT,
        isd_lon=ISD_LON,
        isd_elev_m=ISD_ELEV,
        note="ISD/meteostat coords (39.75N 37.017E 1285m) are wrong; "
             "true airport is 39.8138N 36.9035E 1597m",
    )
    log.info("Station CSV saved: %s", out_path)
    return out_path


# ------------------------------------------------------------------
# 2. Extract ERA5-Land hourly t2m for the nearest cell
# ------------------------------------------------------------------

def era5_hourly_t2m(nc_path: Path, lat: float, lon: float,
                    start: str, end: str) -> tuple[pd.Series, float, float]:
    """Nearest-cell hourly t2m in °C, plus the matched cell coords."""
    ds = xr.open_dataset(nc_path).load()
    cell = ds["t2m"].sel(latitude=lat, longitude=lon, method="nearest")
    actual_lat = float(cell.latitude)
    actual_lon = float(cell.longitude)
    log.info("ERA5-Land nearest cell to (%.4f, %.4f): (%.2f, %.2f)",
             lat, lon, actual_lat, actual_lon)
    t2m_c = (cell - K0).sel(time=slice(start, end))
    series = t2m_c.to_series()
    series.name = "era5_t2m_c"
    return series, actual_lat, actual_lon


# ------------------------------------------------------------------
# 3. DEM cell elevation lookup
# ------------------------------------------------------------------

def lookup_dem_cell(dem_path: Path, lat: float, lon: float) -> dict | None:
    """Return DEM stats for the ERA5 cell containing (lat, lon), or None."""
    if not dem_path.exists():
        log.info("DEM file not found (%s), skipping elevation lookup", dem_path)
        return None
    ds = xr.open_dataset(dem_path).load()
    cell = ds.sel(latitude=lat, longitude=lon, method="nearest")
    return {
        "dem_mean_m": round(float(cell["dem_mean"]), 1),
        "dem_min_m": round(float(cell["dem_min"]), 1),
        "dem_max_m": round(float(cell["dem_max"]), 1),
        "note": "GLO-30 DEM mean approximates but is not ERA5-Land model orography",
    }


# ------------------------------------------------------------------
# 4. Comparison chart and stats
# ------------------------------------------------------------------

def plot_hourly(station: pd.Series, era5: pd.Series,
                station_elev: int, out_path: Path) -> Path:
    """Hourly overlay: station temp vs ERA5-Land t2m."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(station.index, station.values, lw=0.8, color="#d62728",
            label=f"Station WMO {STATION_WMO} (airport LTAR, {station_elev} m)")
    ax.plot(era5.index, era5.values, lw=0.8, color="#1f77b4", ls="--",
            label="ERA5-Land nearest cell")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_ylabel("2 m temperature (\u00b0C)")
    ax.set_xlabel("Time (UTC)")
    ax.set_title(f"Hourly temperature \u2014 ERA5-Land vs. WMO {STATION_WMO} Sivas, "
                 f"{station.index.min():%d %b} \u2013 {station.index.max():%d %b %Y}")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.autofmt_xdate()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    log.info("Hourly chart saved: %s", out_path)
    return out_path


def _night_windows(season: int) -> list[tuple[str, str, str]]:
    """Return (label, slice_start, slice_end) for key frost nights."""
    if season == 2025:
        return [("night_11_12_apr", "2025-04-11 18:00", "2025-04-12 06:00")]
    elif season == 2016:
        return [
            ("night_20_21_apr", "2016-04-20 18:00", "2016-04-21 06:00"),
            ("night_21_22_apr", "2016-04-21 18:00", "2016-04-22 06:00"),
        ]
    return []


def compute_stats(station: pd.Series, era5: pd.Series,
                  era5_cell_lat: float, era5_cell_lon: float,
                  dem_info: dict | None, season: int = 2025) -> dict:
    """Compute and print bias statistics on matched hours."""
    merged = pd.DataFrame({"station": station, "era5": era5}).dropna()
    diff = merged["era5"] - merged["station"]
    mean_bias = float(diff.mean())
    mae = float(diff.abs().mean())
    rmse = float(np.sqrt((diff ** 2).mean()))

    stats: dict = {
        "season": season,
        "station_wmo": STATION_WMO,
        "station_name": "Sivas Nuri Demirag Airport (LTAR)",
        "station_coords_true": {
            "lat": AIRPORT_LAT, "lon": AIRPORT_LON, "elev_m": AIRPORT_ELEV,
            "elev_source": AIRPORT_ELEV_SOURCE,
        },
        "station_coords_isd_meteostat": {
            "lat": ISD_LAT, "lon": ISD_LON, "elev_m": ISD_ELEV,
            "note": "NOAA ISD and meteostat both list these wrong coordinates",
        },
        "era5_cell": {"lat": era5_cell_lat, "lon": era5_cell_lon},
        "matched_hours": len(merged),
        "mean_bias_era5_minus_station_c": round(mean_bias, 2),
        "mae_c": round(mae, 2),
        "rmse_c": round(rmse, 2),
    }

    if dem_info is not None:
        stats["era5_cell_elevation_glo30"] = dem_info
        cell_dem_mean = dem_info["dem_mean_m"]
    else:
        stats["era5_cell_elevation_glo30"] = "DEM file not available"
        cell_dem_mean = None

    # Key frost nights
    for label, s_start, s_end in _night_windows(season):
        night = merged.loc[s_start:s_end]
        if len(night) > 0:
            stats[label] = {
                "station_min_c": round(float(night["station"].min()), 2),
                "station_min_time_utc": str(night["station"].idxmin()),
                "era5_min_c": round(float(night["era5"].min()), 2),
                "era5_min_time_utc": str(night["era5"].idxmin()),
            }

    # Print summary
    print(f"\n===  Hourly ERA5-Land vs. WMO {STATION_WMO} (Sivas airport LTAR) — season {season}  ===")
    print(f"Station elevation:   {AIRPORT_ELEV} m ({AIRPORT_ELEV_SOURCE})")
    if cell_dem_mean is not None:
        print(f"ERA5 cell DEM mean:  {cell_dem_mean} m "
              f"(GLO-30; approximates but is not ERA5-Land model orography)")
        print(f"Elevation diff:      {AIRPORT_ELEV - cell_dem_mean:+.0f} m "
              f"(station minus cell DEM mean)")
    else:
        print("ERA5 cell elevation: unknown (run dem_glo30.py first)")
    print(f"ERA5 cell:           ({era5_cell_lat:.2f}, {era5_cell_lon:.2f})")
    print(f"Matched hours:       {len(merged)}")
    print(f"Mean bias:           {mean_bias:+.2f} \u00b0C")
    print(f"MAE:                 {mae:.2f} \u00b0C")
    print(f"RMSE:                {rmse:.2f} \u00b0C")
    for label, _, _ in _night_windows(season):
        if label in stats:
            n = stats[label]
            print(f"\n{label.replace('_', ' ').title()} (18 UTC - 06 UTC):")
            print(f"  Station min:  {n['station_min_c']:.1f} \u00b0C at {n['station_min_time_utc']}")
            print(f"  ERA5 min:     {n['era5_min_c']:.1f} \u00b0C at {n['era5_min_time_utc']}")
            print(f"  Difference:   {n['era5_min_c'] - n['station_min_c']:+.1f} \u00b0C")
    print()
    return stats


# ------------------------------------------------------------------
# 5. Orchestrate
# ------------------------------------------------------------------

def run(season: int = 2025) -> dict:
    cfg = load_config()
    sc = season_config(season)
    external_dir = project_path(cfg["paths"]["external"])
    fig_dir = project_path(sc["figures_dir"])
    raw_dir = project_path(sc["raw_dir"])
    rep_dir = project_path(cfg["paths"]["reports"])

    station_csv = external_dir / f"sivas_wmo17090_hourly_apr{season}.csv"
    nc_path = raw_dir / f"era5land_sivas_{season}-04.nc"
    dem_path = external_dir / "sivas_dem_glo30.nc"
    chart_path = fig_dir / "era5_vs_station_hourly.png"
    report_path = rep_dir / f"station_comparison_{season}.json"

    # Date ranges for station comparison
    if season == 2025:
        start_dt = datetime(2025, 4, 1)
        end_dt = datetime(2025, 4, 20, 23, 59)
        era5_start, era5_end = "2025-04-01", "2025-04-20T23:00"
    elif season == 2016:
        start_dt = datetime(2016, 4, 15)
        end_dt = datetime(2016, 4, 30, 23, 59)
        era5_start, era5_end = "2016-04-15", "2016-04-30T23:00"
    else:
        start_dt = datetime(season, 4, 1)
        end_dt = datetime(season, 4, 30, 23, 59)
        era5_start = f"{season}-04-01"
        era5_end = f"{season}-04-30T23:00"

    # 1. Fetch and save hourly station data
    station_df = fetch_station_hourly(start_dt, end_dt)
    save_station_csv(station_df, station_csv)
    station_temp = station_df["temp"].copy()
    station_temp.index = pd.to_datetime(station_temp.index)

    # 2. Extract ERA5-Land hourly t2m for the cell at the TRUE airport location
    if not nc_path.exists():
        raise FileNotFoundError(
            f"ERA5-Land file not found: {nc_path}\n"
            f"Run:  python -m src.acquisition.era5_land_ee --project <ID> --months {season}-04 --season {season}"
        )
    era5_temp, cell_lat, cell_lon = era5_hourly_t2m(
        nc_path, AIRPORT_LAT, AIRPORT_LON,
        start=era5_start, end=era5_end)

    # 3. DEM elevation for the matched cell
    dem_info = lookup_dem_cell(dem_path, cell_lat, cell_lon)

    # 4. Plot
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_hourly(station_temp, era5_temp, AIRPORT_ELEV, chart_path)

    # 5. Stats and report
    stats = compute_stats(station_temp, era5_temp, cell_lat, cell_lon, dem_info, season=season)
    rep_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    log.info("Report saved: %s", report_path)
    return stats


if __name__ == "__main__":
    import argparse as _ap
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = _ap.ArgumentParser(description=__doc__)
    p.add_argument("--season", type=int, default=2025, help="Spring year (default 2025)")
    args = p.parse_args()
    run(season=args.season)
