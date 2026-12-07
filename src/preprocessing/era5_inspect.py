"""Blueprint step 7: open downloaded ERA5-Land files and check them visually.

Produces, per run:
  outputs/figures/era5_min_t2m_map.png      coldest hour per cell, with district borders
  outputs/figures/era5_t2m_timeseries.png   province-mean / coldest-cell hourly 2 m temperature
  outputs/reports/era5_inspection.json      grid, time coverage, NaN share, frost-hour counts

Run:  python -m src.preprocessing.era5_inspect
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from src.config.settings import load_config, project_path, season_config
from src.preprocessing.grid_districts import assign_cells, load_boundaries

log = logging.getLogger(__name__)
K0 = 273.15


def open_raw(files: list[Path] | None = None, season: int = 2025) -> xr.Dataset:
    if files is None:
        sc = season_config(season)
        raw_dir = project_path(sc["raw_dir"])
        files = sorted(raw_dir.glob("era5land_sivas_*.nc"))
    if not files:
        raise FileNotFoundError("No ERA5-Land files found. Run the download first.")
    parts = [xr.open_dataset(f).load() for f in files]
    return xr.concat(parts, dim="time").sortby("time")


def _frost_stats(t2m_c: xr.DataArray, mask: xr.DataArray) -> dict:
    """Frost-hour stats for cells where mask is True."""
    below0 = (t2m_c < 0).sum("time").where(mask)
    return {
        "median": float(below0.median()),
        "max": float(below0.max()),
    }


def _t2m_extremes(t2m_c: xr.DataArray, mask: xr.DataArray) -> dict:
    """Min t2m and when it happened, restricted to cells where mask is True."""
    masked = t2m_c.where(mask)
    min_val = float(masked.min())
    # Find the time of the global minimum across masked cells
    min_time = str(masked.min(["latitude", "longitude"]).idxmin("time").values)
    return {"t2m_min_c": round(min_val, 2), "t2m_min_time_utc": min_time}


def _district_table(ds: xr.Dataset, grid: xr.Dataset,
                    time_slice: slice | None = None) -> list[dict]:
    """Per-district lowest t2m and when it happened.

    If *time_slice* is given, restrict the time dimension first.
    """
    t2m_c = ds["t2m"] - K0
    if time_slice is not None:
        t2m_c = t2m_c.sel(time=time_slice)
    districts = np.unique(grid["district"].values)
    rows = []
    for name in sorted(districts):
        if name == "":
            continue
        mask = grid["district"] == name
        masked = t2m_c.where(mask)
        min_val = float(masked.min())
        min_time = str(masked.min(["latitude", "longitude"]).idxmin("time").values)
        rows.append({
            "district": name,
            "t2m_min_c": round(min_val, 2),
            "t2m_min_time_utc": min_time,
        })
    return rows


def summarise(ds: xr.Dataset, grid: xr.Dataset) -> dict:
    t = pd.DatetimeIndex(ds.time.values)
    full = pd.date_range(t.min(), t.max(), freq="h")
    t2m_c = ds["t2m"] - K0

    land = np.isfinite(ds["t2m"]).any("time")
    prov_mask = grid["in_province"]

    # Province-only stats
    prov_extremes = _t2m_extremes(t2m_c, prov_mask)
    prov_frost = _frost_stats(t2m_c, prov_mask)

    # Full-box stats
    box_extremes = _t2m_extremes(t2m_c, land)
    box_frost = _frost_stats(t2m_c, land)

    # Per-district tables: full period and 9-13 April 2025
    district_full = _district_table(ds, grid)
    district_april = _district_table(
        ds, grid, time_slice=slice("2025-04-09", "2025-04-13T23:00"))

    return {
        "first_utc": str(t.min()), "last_utc": str(t.max()),
        "time_steps": int(t.size), "missing_hours": int(len(full.difference(t))),
        "grid_lat_lon": [int(ds.sizes["latitude"]), int(ds.sizes["longitude"])],
        "land_cells": int(land.sum()),
        "province_cells": int(prov_mask.sum()),
        "lat_range": [float(ds.latitude.min()), float(ds.latitude.max())],
        "lon_range": [float(ds.longitude.min()), float(ds.longitude.max())],
        "nan_share": {v: round(float(ds[v].isnull().mean()), 4) for v in ds.data_vars},
        "province": {
            **prov_extremes,
            "frost_hours_per_cell_t2m_lt_0c": prov_frost,
        },
        "full_box": {
            **box_extremes,
            "frost_hours_per_cell_t2m_lt_0c": box_frost,
        },
        "district_summary_full_period": district_full,
        "district_summary_9_13_apr_2025": district_april,
    }


def plot(ds: xr.Dataset, grid: xr.Dataset, out_dir: Path) -> list[Path]:
    cfg = load_config()["aoi"]["boundaries"]
    province = gpd.read_file(project_path(cfg["province_file"]))
    districts = gpd.read_file(project_path(cfg["districts_file"]))

    t2m_c = ds["t2m"] - K0
    tmin = t2m_c.min("time")
    prov_mask = grid["in_province"]

    # --- Map: coldest hour per cell, with greyed-out non-province cells ---
    fig, ax = plt.subplots(figsize=(8, 6.5))

    # Grey background for cells outside province
    grey = tmin.where(~prov_mask)
    grey.plot(ax=ax, cmap="Greys", vmin=-30, vmax=20, add_colorbar=False, alpha=0.4)

    # Province cells with the real colour scale
    prov_tmin = tmin.where(prov_mask)
    prov_tmin.plot(ax=ax, cmap="Blues_r",
                   cbar_kwargs={"label": "Lowest hourly 2 m temperature (\u00b0C)"})

    # Province outline bold, district borders thinner
    province.boundary.plot(ax=ax, color="#000", linewidth=1.8)
    districts.boundary.plot(ax=ax, color="#333", linewidth=0.6)
    for _, r in districts.iterrows():
        p = r.geometry.representative_point()
        ax.annotate(r["district"], (p.x, p.y), fontsize=7, ha="center", color="#222")
    t = pd.DatetimeIndex(ds.time.values)
    ax.set_title(f"ERA5-Land coldest hour per cell, {t.min():%d %b %Y} \u2013 {t.max():%d %b %Y}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    p1 = out_dir / "era5_min_t2m_map.png"
    fig.tight_layout(); fig.savefig(p1, dpi=150); plt.close(fig)

    # --- Time series: province cells only ---
    prov_t2m = t2m_c.where(prov_mask)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t, prov_t2m.mean(["latitude", "longitude"]), lw=0.8, color="#555",
            label="Province mean")
    ax.plot(t, prov_t2m.min(["latitude", "longitude"]), lw=0.8, color="#1f5fa8",
            label="Coldest province cell")
    ax.axhline(0, color="#b33", lw=0.8, ls="--")
    ax.set_ylabel("2 m temperature (\u00b0C)"); ax.set_xlabel("Time (UTC)")
    ax.legend(frameon=False); ax.set_title("Hourly 2 m temperature across Sivas province")
    p2 = out_dir / "era5_t2m_timeseries.png"
    fig.tight_layout(); fig.savefig(p2, dpi=150); plt.close(fig)
    return [p1, p2]


def run(files: list[Path] | None = None) -> dict:
    cfg = load_config()
    ds = open_raw(files)

    province_gdf, districts_gdf = load_boundaries()
    grid = assign_cells(ds, districts_gdf, province_gdf)

    report = summarise(ds, grid)
    fig_dir = project_path(cfg["paths"]["figures"]); fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = project_path(cfg["paths"]["reports"]); rep_dir.mkdir(parents=True, exist_ok=True)
    report["figures"] = [str(p.name) for p in plot(ds, grid, fig_dir)]
    (rep_dir / "era5_inspection.json").write_text(json.dumps(report, indent=2))
    log.info(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()