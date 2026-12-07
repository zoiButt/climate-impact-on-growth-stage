"""Download ERA5-Land snow variables (snow_depth, snow_cover) for Sivas.

Writes to data/raw/era5_land_snow/ so the existing validated raw files stay
untouched.  Same grid, same validation logic, manifest entries.

Run:
    python -m src.acquisition.era5_land_snow --project YOUR_GCP_PROJECT_ID
    python -m src.acquisition.era5_land_snow --project YOUR_GCP_PROJECT_ID --months 2025-04
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.acquisition import manifest
from src.acquisition.era5_land_ee import (
    aoi_bounds, expected_hours, month_windows, snap_window, tidy, validate,
)
from src.config.settings import load_config, project_path, season_config

log = logging.getLogger(__name__)

# Plausible raw-unit ranges for snow variables
RAW_RANGES_SNOW = {
    "sd": (-1e-20, 15.0),    # snow depth in metres; tiny negatives from numerical noise
    "snowc": (0.0, 100.1),   # percent (0-100); allow tiny float overshoot
}


def download_snow(project: str, months: list[str] | None = None,
                  overwrite: bool = False, season: int = 2025) -> list[Path]:
    import ee

    cfg = load_config()
    ecfg = cfg["era5_land"]
    sc = season_config(season)
    snow_vars = ecfg["snow_variables"]
    ee.Initialize(project=project)

    bands = [v["band"] for v in snow_vars.values()]
    band_to_short = {v["band"]: k for k, v in snow_vars.items()}
    units = {k: v["units"] for k, v in snow_vars.items()}

    coll = ee.ImageCollection(ecfg["ee_collection"])
    available = coll.first().bandNames().getInfo()
    missing = [b for b in bands if b not in available]
    if missing:
        raise ValueError(f"Bands not in {ecfg['ee_collection']}: {missing}")
    proj = coll.first().select(bands[0]).projection().getInfo()
    log.info("Native projection: %s %s", proj.get("crs"), proj.get("transform"))

    _, bounds = aoi_bounds(cfg["aoi"]["buffer_deg"])
    grid = snap_window(bounds, proj["transform"])
    log.info("Request grid: width x height = %s", grid["shape_2d"])

    out_dir = project_path(sc["snow_raw_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Temporarily patch RAW_RANGES so validate() can check snow variables
    from src.acquisition import era5_land_ee
    orig_ranges = era5_land_ee.RAW_RANGES.copy()
    era5_land_ee.RAW_RANGES.update(RAW_RANGES_SNOW)

    written = []
    try:
        for a, b in month_windows(sc["pilot_start"], sc["pilot_end"]):
            tag = a.strftime("%Y-%m")
            if months and tag not in months:
                continue
            dest = out_dir / f"era5land_snow_sivas_{tag}.nc"
            if dest.exists() and not overwrite:
                log.info("%s exists, skipping", dest.name)
                continue
            ic = coll.filterDate(
                a.strftime("%Y-%m-%dT%H:%M:%S"),
                b.strftime("%Y-%m-%dT%H:%M:%S"),
            ).select(bands)
            n = ic.size().getInfo()
            log.info("%s: %d images (expected %d)", tag, n, expected_hours(a, b))
            ds = xr.open_dataset(ic, engine="ee", crs=proj["crs"], **grid)
            ds = tidy(ds.load(), band_to_short, units)
            report = validate(ds, a, b, list(band_to_short.values()))
            ds.attrs.update({
                "source": f"Google Earth Engine {ecfg['ee_collection']} (snow variables)",
                "time_window_utc": f"[{a.isoformat()}, {b.isoformat()})",
                "variables": list(band_to_short.values()),
            })
            tmp = dest.with_suffix(".nc.part")
            ds.to_netcdf(tmp)
            tmp.rename(dest)
            manifest.record(
                dest, source=ds.attrs["source"], ee_project=project,
                bands=bands, time_window_utc=ds.attrs["time_window_utc"],
                grid=grid, validation=report,
            )
            log.info("Wrote %s  %s", dest.name, report["grid_shape_lat_lon"])
            written.append(dest)
    finally:
        era5_land_ee.RAW_RANGES = orig_ranges

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--months", nargs="*")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--season", type=int, default=2025, help="Spring year (default 2025)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download_snow(args.project, args.months, args.overwrite, season=args.season)


if __name__ == "__main__":
    main()
