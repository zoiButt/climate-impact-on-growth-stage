"""Tests for grid-cell-to-district assignment."""
import geopandas as gpd
import numpy as np
import pytest
import xarray as xr

from src.config.settings import load_config, project_path
from src.preprocessing.grid_districts import assign_cells, load_boundaries


@pytest.fixture(scope="module")
def boundaries():
    return load_boundaries()


@pytest.fixture(scope="module")
def grid(boundaries):
    """Build a small dataset matching the ERA5-Land grid over Sivas and run assign_cells."""
    cfg = load_config()
    # Use the actual ERA5 grid coordinates (24 lat × 32 lon, 0.1° spacing)
    lats = np.round(np.arange(40.7, 38.35, -0.1), 1)   # north-first, 24 values
    lons = np.round(np.arange(35.8, 38.95, 0.1), 1)     # 32 values
    # Minimal dataset — just needs latitude/longitude coords
    ds = xr.Dataset(coords={"latitude": lats, "longitude": lons})
    province_gdf, districts_gdf = boundaries
    return assign_cells(ds, districts_gdf, province_gdf)


def test_grid_has_expected_variables(grid):
    assert "in_province" in grid
    assert "overlap_fraction" in grid
    assert "district" in grid


def test_province_cells_fewer_than_full_box(grid):
    total_cells = grid.sizes["latitude"] * grid.sizes["longitude"]
    prov_cells = int(grid["in_province"].sum())
    assert 0 < prov_cells < total_cells, "Some cells should be inside, some outside"


def test_overlap_fraction_range(grid):
    frac = grid["overlap_fraction"].values
    assert frac.min() >= 0.0
    assert frac.max() <= 1.0
    # Cells marked in_province must have positive overlap
    in_prov = grid["in_province"].values
    assert (frac[in_prov] > 0).all()
    # Cells outside must have zero overlap
    assert (frac[~in_prov] == 0).all()


def test_every_province_cell_has_a_district(grid):
    in_prov = grid["in_province"].values
    districts = grid["district"].values
    for i in range(grid.sizes["latitude"]):
        for j in range(grid.sizes["longitude"]):
            if in_prov[i, j]:
                assert districts[i, j] != "", f"Cell ({i},{j}) in province but no district"
            else:
                assert districts[i, j] == "", f"Cell ({i},{j}) outside province but has district"


def test_all_17_districts_represented(grid):
    districts = set(grid["district"].values.flat)
    districts.discard("")
    assert len(districts) == 17, f"Expected 17 districts, got {len(districts)}: {districts}"
    assert "Merkez" in districts


def test_merkez_cell_is_near_sivas_center(grid):
    """Sivas city center is roughly 39.75 N, 37.0 E — Merkez must include cells nearby."""
    lats = grid.latitude.values
    lons = grid.longitude.values
    districts = grid["district"].values
    # Find the cell nearest to Sivas center
    lat_idx = int(np.argmin(np.abs(lats - 39.75)))
    lon_idx = int(np.argmin(np.abs(lons - 37.0)))
    assert districts[lat_idx, lon_idx] == "Merkez"