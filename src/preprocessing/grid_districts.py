"""Assign ERA5-Land grid cells to Sivas province and districts.

Pure functions with no side effects or file I/O (except load_boundaries,
which is a convenience loader).

Usage:
    from src.preprocessing.grid_districts import assign_cells, load_boundaries

    province_gdf, districts_gdf = load_boundaries()
    grid_ds = assign_cells(ds, districts_gdf, province_gdf)
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import xarray as xr
from shapely.geometry import box

from src.config.settings import load_config, project_path


def load_boundaries() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Read province and district GeoJSON files using config paths.

    Returns (province_gdf, districts_gdf).
    """
    cfg = load_config()["aoi"]["boundaries"]
    province_gdf = gpd.read_file(project_path(cfg["province_file"]))
    districts_gdf = gpd.read_file(project_path(cfg["districts_file"]))
    return province_gdf, districts_gdf


def assign_cells(
    ds: xr.Dataset,
    districts_gdf: gpd.GeoDataFrame,
    province_gdf: gpd.GeoDataFrame,
) -> xr.Dataset:
    """Assign each ERA5-Land grid cell to Sivas province and its district.

    Parameters
    ----------
    ds : xr.Dataset
        ERA5-Land dataset with ``latitude`` and ``longitude`` coordinates.
    districts_gdf : gpd.GeoDataFrame
        District boundaries (must have a ``district`` column and CRS EPSG:4326).
    province_gdf : gpd.GeoDataFrame
        Province boundary (one or more rows whose union is the province).

    Returns
    -------
    xr.Dataset with variables:
        in_province      : bool   (latitude, longitude)
        overlap_fraction : float  (latitude, longitude)
        district         : str    (latitude, longitude) — largest-overlap district,
                           empty string for cells outside the province.
    """
    lats = ds.latitude.values
    lons = ds.longitude.values

    # Infer resolution from coordinate spacing (avoid hard-coding 0.1)
    lat_res = abs(float(np.diff(lats).mean())) if len(lats) > 1 else 0.1
    lon_res = abs(float(np.diff(lons).mean())) if len(lons) > 1 else 0.1
    half_lat = lat_res / 2.0
    half_lon = lon_res / 2.0

    # Ensure both GeoDataFrames are in EPSG:4326
    if province_gdf.crs is not None and province_gdf.crs.to_epsg() != 4326:
        province_gdf = province_gdf.to_crs(epsg=4326)
    if districts_gdf.crs is not None and districts_gdf.crs.to_epsg() != 4326:
        districts_gdf = districts_gdf.to_crs(epsg=4326)

    # Build a single province geometry for intersection
    province_geom = province_gdf.geometry.union_all()

    # Prepare output arrays
    n_lat, n_lon = len(lats), len(lons)
    in_province = np.zeros((n_lat, n_lon), dtype=bool)
    overlap_frac = np.zeros((n_lat, n_lon), dtype=float)
    district_arr = np.full((n_lat, n_lon), "", dtype=object)

    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            cell = box(
                lon - half_lon, lat - half_lat,
                lon + half_lon, lat + half_lat,
            )
            intersection = cell.intersection(province_geom)
            if intersection.is_empty:
                continue

            frac = intersection.area / cell.area
            in_province[i, j] = True
            overlap_frac[i, j] = frac

            # Find district with largest overlap
            best_name = ""
            best_area = 0.0
            for _, row in districts_gdf.iterrows():
                d_inter = cell.intersection(row.geometry)
                if not d_inter.is_empty and d_inter.area > best_area:
                    best_area = d_inter.area
                    best_name = row["district"]
            district_arr[i, j] = best_name

    return xr.Dataset(
        {
            "in_province": (["latitude", "longitude"], in_province),
            "overlap_fraction": (["latitude", "longitude"], overlap_frac),
            "district": (["latitude", "longitude"], district_arr),
        },
        coords={"latitude": lats, "longitude": lons},
    )