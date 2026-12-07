"""Phase 2: download hourly ERA5-Land for the Sivas AOI from Google Earth Engine.

- Keeps the native 0.1 deg ERA5-Land grid (no resampling): the request window is
  snapped to the collection's own pixel edges.
- Keeps raw units (Kelvin, metres, m s-1). Unit conversion happens later, in preprocessing.
- Writes one NetCDF per month to data/raw/era5_land/ and a manifest line per file.
- Validates every file after writing (hour count, duplicates, ranges, NaN share).

First-time setup on your Mac:
    earthengine authenticate          # opens a browser once
Run:
    python -m src.acquisition.era5_land_ee --project YOUR_GCP_PROJECT_ID
    python -m src.acquisition.era5_land_ee --project YOUR_GCP_PROJECT_ID --months 2025-04   # just one month
"""
from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from src.acquisition import manifest
from src.config.settings import load_config, project_path, season_config

log = logging.getLogger(__name__)

# Plausible physical ranges in RAW units, used only to flag broken downloads.
RAW_RANGES = {
    "t2m": (200.0, 330.0), "d2m": (190.0, 320.0), "skt": (190.0, 350.0), "stl1": (230.0, 330.0),
    "swvl1": (0.0, 1.0), "u10": (-60.0, 60.0), "v10": (-60.0, 60.0), "tp": (-1e-6, 0.2),
}


# ---------- pure helpers (unit-tested, no Earth Engine needed) ----------

def month_windows(start: str, end_exclusive: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split [start, end) into calendar-month windows, all UTC, end exclusive."""
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end_exclusive, tz="UTC")
    edges = list(pd.date_range(s.floor("D").replace(day=1), e, freq="MS", tz="UTC"))
    edges = sorted({max(s, x) for x in edges} | {s, e})
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if a < b]


def snap_window(bounds: tuple[float, float, float, float],
                native_transform: list[float]) -> dict:
    """Grid params covering `bounds` that land exactly on the native pixel edges.

    native_transform: [sx, 0, x0, 0, sy, y0] (sy negative, north-up), as returned by
    ee.Projection.getInfo()['transform'].
    """
    sx, _, x0, _, sy, y0 = native_transform[:6]
    if sy >= 0:
        raise ValueError("Expected a north-up grid (negative y scale)")
    xmin, ymin, xmax, ymax = bounds
    c0 = math.floor((xmin - x0) / sx)
    c1 = math.ceil((xmax - x0) / sx)
    r0 = math.floor((ymax - y0) / sy)   # sy < 0: top row
    r1 = math.ceil((ymin - y0) / sy)
    origin_x, origin_y = x0 + c0 * sx, y0 + r0 * sy
    return {
        "crs_transform": (sx, 0.0, round(origin_x, 10), 0.0, sy, round(origin_y, 10)),
        "shape_2d": (c1 - c0, r1 - r0),   # (width, height)
    }


def expected_hours(a: pd.Timestamp, b: pd.Timestamp) -> int:
    return int((b - a) / pd.Timedelta("1h"))


def tidy(ds: xr.Dataset, band_to_short: dict[str, str], units: dict[str, str]) -> xr.Dataset:
    """Rename bands/dims, sort coords, attach units and provenance attributes."""
    ds = ds.rename({b: s for b, s in band_to_short.items() if b in ds})
    ren = {d: n for d, n in (("x", "longitude"), ("y", "latitude"), ("lon", "longitude"), ("lat", "latitude")) if d in ds.dims}
    ds = ds.rename(ren).sortby("time").sortby("latitude", ascending=False).sortby("longitude")
    if ds["time"].dtype.kind == "M" and getattr(ds["time"].dt, "tz", None) is None:
        ds["time"].attrs["timezone"] = "UTC"
    for s, u in units.items():
        if s in ds:
            ds[s].attrs["units"] = u
    ds = ds.transpose("time", "latitude", "longitude")
    return ds


def validate(ds: xr.Dataset, a: pd.Timestamp, b: pd.Timestamp, short_names: list[str]) -> dict:
    """Checks a downloaded month. Raises on hard failures, returns a report."""
    times = pd.DatetimeIndex(ds["time"].values)
    n_exp = expected_hours(a, b)
    problems = []
    if len(times) != n_exp:
        problems.append(f"{len(times)} time steps, expected {n_exp}")
    if times.has_duplicates:
        problems.append("duplicate timestamps")
    if len(times) and (times.min() != a.tz_localize(None) or times.max() != (b - pd.Timedelta('1h')).tz_localize(None)):
        problems.append(f"time span {times.min()} .. {times.max()} != {a} .. {b - pd.Timedelta('1h')}")
    missing_vars = [v for v in short_names if v not in ds]
    if missing_vars:
        problems.append(f"missing variables {missing_vars}")

    var_report = {}
    for v in short_names:
        if v not in ds:
            continue
        arr = ds[v].values
        lo, hi = RAW_RANGES[v]
        finite = arr[np.isfinite(arr)]
        nan_share = float(1 - finite.size / arr.size) if arr.size else 1.0
        out_of_range = int(((finite < lo) | (finite > hi)).sum())
        var_report[v] = {
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "nan_share": round(nan_share, 4),
            "out_of_range": out_of_range,
        }
        if out_of_range:
            problems.append(f"{v}: {out_of_range} values outside {lo}..{hi} (check units)")
        if nan_share > 0.5:
            problems.append(f"{v}: {nan_share:.0%} NaN")
    report = {
        "time_steps": len(times), "expected_time_steps": n_exp,
        "grid_shape_lat_lon": [int(ds.sizes["latitude"]), int(ds.sizes["longitude"])],
        "variables": var_report,
    }
    if problems:
        raise ValueError("Validation failed: " + "; ".join(problems))
    return report


# ---------- Earth Engine part ----------

def aoi_bounds(buffer_deg: float) -> tuple[gpd.GeoDataFrame, tuple[float, float, float, float]]:
    cfg = load_config()["aoi"]
    prov = gpd.read_file(project_path(cfg["boundaries"]["province_file"])).to_crs("EPSG:4326")
    xmin, ymin, xmax, ymax = prov.total_bounds
    return prov, (xmin - buffer_deg, ymin - buffer_deg, xmax + buffer_deg, ymax + buffer_deg)


def download(project: str, months: list[str] | None = None, overwrite: bool = False,
             season: int = 2025) -> list[Path]:
    import ee  # imported here so tests run without Earth Engine installed/authenticated

    cfg = load_config()
    ecfg = cfg["era5_land"]
    sc = season_config(season)
    ee.Initialize(project=project)

    bands = [v["band"] for v in ecfg["variables"].values()]
    band_to_short = {v["band"]: k for k, v in ecfg["variables"].items()}
    units = {k: v["units"] for k, v in ecfg["variables"].items()}

    coll = ee.ImageCollection(ecfg["ee_collection"])
    available = coll.first().bandNames().getInfo()
    missing = [b for b in bands if b not in available]
    if missing:
        raise ValueError(f"Bands not in {ecfg['ee_collection']}: {missing}. Available: {available}")
    proj = coll.first().select(bands[0]).projection().getInfo()
    log.info("Native projection: %s %s", proj.get("crs"), proj.get("transform"))
    _, bounds = aoi_bounds(cfg["aoi"]["buffer_deg"])
    grid = snap_window(bounds, proj["transform"])
    log.info("Request grid: width x height = %s", grid["shape_2d"])

    out_dir = project_path(sc["raw_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for a, b in month_windows(sc["pilot_start"], sc["pilot_end"]):
        tag = a.strftime("%Y-%m")
        if months and tag not in months:
            continue
        dest = out_dir / f"era5land_sivas_{tag}.nc"
        if dest.exists() and not overwrite:
            log.info("%s exists, skipping (use --overwrite to replace)", dest.name)
            continue
        ic = coll.filterDate(a.strftime("%Y-%m-%dT%H:%M:%S"), b.strftime("%Y-%m-%dT%H:%M:%S")).select(bands)
        n = ic.size().getInfo()
        log.info("%s: %d images (expected %d)", tag, n, expected_hours(a, b))
        ds = xr.open_dataset(ic, engine="ee", crs=proj["crs"], **grid)
        ds = tidy(ds.load(), band_to_short, units)
        report = validate(ds, a, b, list(band_to_short.values()))
        ds.attrs.update({
            "source": f"Google Earth Engine {ecfg['ee_collection']} (Copernicus ERA5-Land, ECMWF)",
            "time_window_utc": f"[{a.isoformat()}, {b.isoformat()})",
            "request_bounds_lon_lat": list(bounds),
            "native_crs": proj["crs"], "native_transform": list(proj["transform"]),
            "note": "Raw units, native grid, no resampling. Precipitation is total_precipitation_hourly.",
        })
        tmp = dest.with_suffix(".nc.part")
        ds.to_netcdf(tmp)
        tmp.rename(dest)
        manifest.record(dest, source=ds.attrs["source"], ee_project=project, bands=bands,
                        time_window_utc=ds.attrs["time_window_utc"], grid=grid, crs=proj["crs"],
                        validation=report)
        log.info("Wrote %s  %s", dest.name, report["grid_shape_lat_lon"])
        written.append(dest)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="Google Cloud project ID registered for Earth Engine")
    ap.add_argument("--months", nargs="*", help="Only these months, e.g. 2025-04 2025-05")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--season", type=int, default=2025, help="Spring year (default 2025)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download(args.project, args.months, args.overwrite, season=args.season)


if __name__ == "__main__":
    main()
