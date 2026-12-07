"""Tests for the GLO-30 DEM grid alignment with ERA5-Land files."""
import numpy as np
import pytest
import xarray as xr

from src.config.settings import load_config, project_path

DEM_PATH = project_path("data/external/sivas_dem_glo30.nc")


@pytest.mark.skipif(not DEM_PATH.exists(), reason="DEM file not downloaded yet")
def test_dem_grid_matches_era5():
    """DEM lat/lon coordinates must exactly match the ERA5-Land files."""
    cfg = load_config()
    era5_dir = project_path(cfg["paths"]["raw"]) / "era5_land"
    era5_files = sorted(era5_dir.glob("era5land_sivas_*.nc"))
    assert len(era5_files) > 0, "No ERA5-Land files to compare against"

    era5 = xr.open_dataset(era5_files[0])
    dem = xr.open_dataset(DEM_PATH)

    np.testing.assert_array_almost_equal(dem.latitude.values, era5.latitude.values, decimal=6)
    np.testing.assert_array_almost_equal(dem.longitude.values, era5.longitude.values, decimal=6)
    assert dem.sizes["latitude"] == era5.sizes["latitude"]
    assert dem.sizes["longitude"] == era5.sizes["longitude"]

    era5.close()
    dem.close()


@pytest.mark.skipif(not DEM_PATH.exists(), reason="DEM file not downloaded yet")
def test_dem_has_expected_variables():
    dem = xr.open_dataset(DEM_PATH)
    assert "dem_mean" in dem
    assert "dem_min" in dem
    assert "dem_max" in dem
    # Min <= Mean <= Max everywhere
    assert (dem["dem_min"].values <= dem["dem_mean"].values + 0.1).all()
    assert (dem["dem_mean"].values <= dem["dem_max"].values + 0.1).all()
    dem.close()


@pytest.mark.skipif(not DEM_PATH.exists(), reason="DEM file not downloaded yet")
def test_dem_sivas_elevation_range():
    """Sivas province ranges roughly 400-3000 m; check the DEM is in that ballpark."""
    dem = xr.open_dataset(DEM_PATH)
    # Some cells may be outside the province (buffer area), but all should be
    # land in central Anatolia, so reasonable elevation range
    assert float(dem["dem_min"].min()) > 0, "Should be above sea level"
    assert float(dem["dem_max"].max()) < 4000, "No peaks above 4000 m in Sivas area"
    dem.close()
