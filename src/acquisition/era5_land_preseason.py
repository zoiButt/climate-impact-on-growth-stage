"""Download ERA5-Land t2m (preseason) for Sivas: Sep 2024 – Jan 2025.

Only temperature_2m is needed (for GDD calculation in Phase 7).
Writes to data/raw/era5_land_preseason/ so existing raw files stay untouched.
Same grid, same validation logic, manifest entries.

Run:
    python -m src.acquisition.era5_land_preseason --project YOUR_GCP_PROJECT_ID
    python -m src.acquisition.era5_land_preseason --project YOUR_GCP_PROJECT_ID --months 2024-10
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

RAW_RANGES_PRESEASON = {
    "t2m": (200.0, 330.0),  # Kelvin
}


def download_preseason(
    project: str,
    months: list[str] | None = None,
    overwrite: bool = False,
    season: int = 2025,
) -> list[Path]:
    import ee

    cfg = load_config()
    ecfg = cfg["era5_land"]
    sc = season_config(season)
    pre_vars = ecfg["preseason_variables"]
    ee.Initialize(project=project)

    bands = [v["band"] for v in pre_vars.values()]
    band_to_short = {v["band"]: k for k, v in pre_vars.items()}
    units = {k: v["units"] for k, v in pre_vars.items()}

    coll = ee.ImageCollection(ecfg["ee_collection"])
    available = coll.first().bandNames().getInfo()
    missing = [b for b in bands if b not in available]
    if missing:
        raise ValueError(f"Bands not in {ecfg['ee_collection']}: {missing}")
    proj_info = coll.first().select(bands[0]).projection().getInfo()
    log.info("Native projection: %s %s", proj_info.get("crs"), proj_info.get("transform"))

    _, bounds = aoi_bounds(cfg["aoi"]["buffer_deg"])
    grid = snap_window(bounds, proj_info["transform"])
    log.info("Request grid: width x height = %s", grid["shape_2d"])

    out_dir = project_path(sc["preseason_raw_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Temporarily patch RAW_RANGES so validate() can check preseason variables
    from src.acquisition import era5_land_ee
    orig_ranges = era5_land_ee.RAW_RANGES.copy()
    era5_land_ee.RAW_RANGES.update(RAW_RANGES_PRESEASON)

    written = []
    try:
        for a, b in month_windows(sc["preseason_start"], sc["preseason_end"]):
            tag = a.strftime("%Y-%m")
            if months and tag not in months:
                continue
            dest = out_dir / f"era5land_preseason_sivas_{tag}.nc"
            if dest.exists() and not overwrite:
                log.info("%s exists, skipping", dest.name)
                continue
            ic = coll.filterDate(
                a.strftime("%Y-%m-%dT%H:%M:%S"),
                b.strftime("%Y-%m-%dT%H:%M:%S"),
            ).select(bands)
            n = ic.size().getInfo()
            log.info("%s: %d images (expected %d)", tag, n, expected_hours(a, b))
            ds = xr.open_dataset(ic, engine="ee", crs=proj_info["crs"], **grid)
            ds = tidy(ds.load(), band_to_short, units)
            report = validate(ds, a, b, list(band_to_short.values()))
            ds.attrs.update({
                "source": f"Google Earth Engine {ecfg['ee_collection']} (preseason t2m)",
                "time_window_utc": f"[{a.isoformat()}, {b.isoformat()})",
                "variables": list(band_to_short.values()),
                "purpose": "GDD calculation for growth stage model (Phase 7)",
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
    download_preseason(args.project, args.months, args.overwrite, season=args.season)


if __name__ == "__main__":
    main()
