"""Download Copernicus GLO-30 DEM statistics for every ERA5-Land grid cell over Sivas.

For each 0.1° cell in the ERA5-Land grid (read from an existing NetCDF file),
computes mean, min and max elevation from the COPERNICUS/DEM/GLO30 image (30 m
native resolution) via Google Earth Engine, then saves a small NetCDF with three
2-D variables (dem_mean, dem_min, dem_max) on the same lat/lon coordinates.

Run:
    python -m src.acquisition.dem_glo30 --project YOUR_GCP_PROJECT_ID
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import xarray as xr

from src.acquisition import manifest
from src.config.settings import load_config, project_path

log = logging.getLogger(__name__)

DEM_ASSET = "COPERNICUS/DEM/GLO30_2024_1"
DEM_BAND = "DEM"
CELL_SIZE = 0.1  # degrees, ERA5-Land native spacing


def _find_era5_file() -> Path:
    """Return the path to any existing ERA5-Land NetCDF file in data/raw/era5_land/."""
    cfg = load_config()
    era5_dir = project_path(cfg["paths"]["raw"]) / "era5_land"
    nc_files = sorted(era5_dir.glob("era5land_sivas_*.nc"))
    if not nc_files:
        raise FileNotFoundError(
            f"No ERA5-Land NetCDF files found in {era5_dir}. "
            "Download at least one month first with era5_land_ee.py."
        )
    return nc_files[0]


def _read_grid_coords(nc_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read latitude and longitude 1-D arrays from an ERA5-Land file."""
    with xr.open_dataset(nc_path) as ds:
        lats = ds["latitude"].values.astype(float)
        lons = ds["longitude"].values.astype(float)
    log.info(
        "Grid from %s: %d lats (%.2f .. %.2f), %d lons (%.2f .. %.2f)",
        nc_path.name, len(lats), lats.min(), lats.max(), len(lons), lons.min(), lons.max(),
    )
    return lats, lons


def run(project: str, overwrite: bool = False) -> Path:
    import ee

    cfg = load_config()
    dest = project_path(cfg["paths"]["external"]) / "sivas_dem_glo30.nc"
    if dest.exists() and not overwrite:
        log.info("%s already exists (use --overwrite to replace)", dest)
        return dest

    # --- read coordinates from an existing ERA5-Land file ---
    era5_file = _find_era5_file()
    lats, lons = _read_grid_coords(era5_file)
    n_lats, n_lons = len(lats), len(lons)
    total_cells = n_lats * n_lons
    log.info("Grid: %d rows x %d cols = %d cells", n_lats, n_lons, total_cells)

    # --- initialise Earth Engine ---
    ee.Initialize(project=project)
    # GLO-30 is an ImageCollection; mosaic into a single image
    dem = ee.ImageCollection(DEM_ASSET).select(DEM_BAND).mosaic()
    reducer = ee.Reducer.mean().combine(ee.Reducer.min(), sharedInputs=True) \
                                .combine(ee.Reducer.max(), sharedInputs=True)

    # --- allocate output arrays ---
    dem_mean = np.full((n_lats, n_lons), np.nan, dtype=np.float32)
    dem_min = np.full((n_lats, n_lons), np.nan, dtype=np.float32)
    dem_max = np.full((n_lats, n_lons), np.nan, dtype=np.float32)

    # --- query each cell ---
    half = CELL_SIZE / 2.0
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            cell_idx = i * n_lons + j + 1
            box = ee.Geometry.Rectangle(
                [float(lon - half), float(lat - half),
                 float(lon + half), float(lat + half)]
            )
            result = dem.reduceRegion(
                reducer=reducer,
                geometry=box,
                scale=30,
                bestEffort=True,
            ).getInfo()
            dem_mean[i, j] = result.get(f"{DEM_BAND}_mean", np.nan) or np.nan
            dem_min[i, j] = result.get(f"{DEM_BAND}_min", np.nan) or np.nan
            dem_max[i, j] = result.get(f"{DEM_BAND}_max", np.nan) or np.nan

            if cell_idx % 50 == 0 or cell_idx == total_cells:
                log.info("  %d / %d cells done", cell_idx, total_cells)

    # --- build dataset ---
    ds = xr.Dataset(
        {
            "dem_mean": (["latitude", "longitude"], dem_mean, {"units": "m", "long_name": "Mean elevation (GLO-30)"}),
            "dem_min":  (["latitude", "longitude"], dem_min,  {"units": "m", "long_name": "Min elevation (GLO-30)"}),
            "dem_max":  (["latitude", "longitude"], dem_max,  {"units": "m", "long_name": "Max elevation (GLO-30)"}),
        },
        coords={"latitude": lats, "longitude": lons},
    )
    ds.attrs.update({
        "source": f"Copernicus GLO-30 DEM via Earth Engine ({DEM_ASSET})",
        "grid_note": f"Same {n_lats}x{n_lons} grid as ERA5-Land files (coordinates read from {era5_file.name})",
        "cell_size_deg": CELL_SIZE,
        "reducer_scale_m": 30,
    })

    # --- write ---
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp)
    tmp.rename(dest)
    log.info("Wrote %s  (%d x %d, %.1f MB)", dest.name, n_lats, n_lons, dest.stat().st_size / 1e6)

    manifest.record(
        dest,
        source=f"Copernicus GLO-30 DEM via Earth Engine ({DEM_ASSET})",
        ee_project=project,
        grid_shape=[n_lats, n_lons],
        era5_reference=era5_file.name,
    )
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--project", required=True, help="Google Cloud project ID registered for Earth Engine")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing DEM file")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.project, args.overwrite)


if __name__ == "__main__":
    main()
