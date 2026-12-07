"""Tests for Phase 4 preprocessing: unit conversions and derived variables."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.config.settings import load_config
from src.preprocessing.era5_preprocess import (
    EXPECTED_HOURS,
    compute_relative_humidity,
    compute_wind_direction,
    compute_wind_speed,
    convert_kelvin_to_celsius,
    convert_precipitation,
)

CFG = load_config()["preprocessing"]
RH = CFG["relative_humidity"]


# ------------------------------------------------------------------
# Temperature
# ------------------------------------------------------------------

def test_kelvin_to_celsius_exact():
    da = xr.DataArray([273.15, 373.15, 200.0], dims="x", attrs={"units": "K"})
    result = convert_kelvin_to_celsius(da, 273.15)
    np.testing.assert_array_almost_equal(result.values, [0.0, 100.0, -73.15])
    assert result.attrs["units"] == "degC"


# ------------------------------------------------------------------
# Relative humidity
# ------------------------------------------------------------------

def test_rh_100_when_dewpoint_equals_temp():
    t = xr.DataArray([15.0, 0.0, -10.0], dims="x")
    d = xr.DataArray([15.0, 0.0, -10.0], dims="x")
    rh, n = compute_relative_humidity(t, d, RH["magnus_a"], RH["magnus_b"],
                                      RH["max_clip"], RH["citation"])
    np.testing.assert_array_almost_equal(rh.values, [100.0, 100.0, 100.0])
    assert n == 0


def test_rh_clipped_at_100():
    t = xr.DataArray([15.0], dims="x")
    d = xr.DataArray([16.0], dims="x")  # dewpoint > temp (physically rare)
    rh, n = compute_relative_humidity(t, d, RH["magnus_a"], RH["magnus_b"],
                                      RH["max_clip"], RH["citation"])
    assert rh.item() == 100.0
    assert n == 1


# ------------------------------------------------------------------
# Wind
# ------------------------------------------------------------------

def test_wind_speed_345():
    u = xr.DataArray([3.0], dims="x")
    v = xr.DataArray([4.0], dims="x")
    ws = compute_wind_speed(u, v)
    assert ws.item() == 5.0


def test_wind_direction_from_north():
    """u=0, v=-5: wind blowing southward → FROM north → 0°."""
    u = xr.DataArray([0.0], dims="x")
    v = xr.DataArray([-5.0], dims="x")
    wdir = compute_wind_direction(u, v, calm_threshold=0.0)
    val = wdir.values[0]
    assert abs(val - 0.0) < 1e-10 or abs(val - 360.0) < 1e-10


def test_wind_direction_from_south():
    """u=0, v=5: wind blowing northward → FROM south → 180°."""
    u = xr.DataArray([0.0], dims="x")
    v = xr.DataArray([5.0], dims="x")
    wdir = compute_wind_direction(u, v, calm_threshold=0.0)
    np.testing.assert_almost_equal(wdir.values[0], 180.0)


def test_wind_direction_calm():
    """Calm wind → NaN direction."""
    u = xr.DataArray([0.0], dims="x")
    v = xr.DataArray([0.0], dims="x")
    wdir = compute_wind_direction(u, v, calm_threshold=0.0)
    assert np.isnan(wdir.values[0])


# ------------------------------------------------------------------
# Precipitation
# ------------------------------------------------------------------

def test_precip_m_to_mm():
    tp = xr.DataArray([0.001, 0.0, 0.01], dims="x")
    tp_mm, n = convert_precipitation(tp, factor=1000.0, neg_threshold=-1e-6)
    np.testing.assert_array_almost_equal(tp_mm.values, [1.0, 0.0, 10.0])
    assert n == 0


def test_precip_tiny_neg_clipped():
    tp = xr.DataArray([-5e-7, 0.001], dims="x")
    tp_mm, n = convert_precipitation(tp, factor=1000.0, neg_threshold=-1e-6)
    assert float(tp_mm[0]) == 0.0
    assert n == 1


def test_precip_large_neg_raises():
    tp = xr.DataArray([-1e-5, 0.001], dims="x")
    with pytest.raises(ValueError, match="below"):
        convert_precipitation(tp, factor=1000.0, neg_threshold=-1e-6)


# ------------------------------------------------------------------
# Integration: synthetic full dataset
# ------------------------------------------------------------------

def _make_synthetic(hours=48, ny=3, nx=4):
    """Small synthetic dataset mimicking tidy'd ERA5-Land (short names, lat/lon)."""
    t = pd.date_range("2025-04-01", periods=hours, freq="h")
    lats = np.arange(39.0, 39.0 + 0.1 * ny, 0.1)[::-1]  # north-first
    lons = np.arange(36.0, 36.0 + 0.1 * nx, 0.1)
    shape = (hours, ny, nx)
    rng = np.random.default_rng(42)
    base_k = 278.0 + rng.normal(0, 1, shape)
    return xr.Dataset(
        {
            "t2m": (["time", "latitude", "longitude"], base_k),
            "d2m": (["time", "latitude", "longitude"], base_k - 3.0),  # always below t2m
            "skt": (["time", "latitude", "longitude"], base_k - 1.0),
            "stl1": (["time", "latitude", "longitude"], base_k + 1.0),
            "swvl1": (["time", "latitude", "longitude"], 0.3 + rng.normal(0, 0.01, shape)),
            "u10": (["time", "latitude", "longitude"], rng.normal(0, 2, shape)),
            "v10": (["time", "latitude", "longitude"], rng.normal(0, 2, shape)),
            "tp": (["time", "latitude", "longitude"], np.abs(rng.normal(0, 1e-4, shape))),
        },
        coords={"time": t, "latitude": lats, "longitude": lons},
    )


def test_no_nans_introduced():
    ds = _make_synthetic()
    offset = CFG["kelvin_offset"]
    # Temperature
    for var in CFG["temperature_vars"]:
        c = convert_kelvin_to_celsius(ds[var], offset)
        assert not np.isnan(c.values).any(), f"NaN in {var}_c"
    # Wind speed
    ws = compute_wind_speed(ds["u10"], ds["v10"])
    assert not np.isnan(ws.values).any()
    # Wind direction: allow NaN only where ws == 0
    wdir = compute_wind_direction(ds["u10"], ds["v10"], 0.0)
    ws_zero = (ws.values == 0.0)
    wdir_nan = np.isnan(wdir.values)
    assert (wdir_nan == ws_zero).all(), "NaN in wdir only where wind is calm"
    # RH
    t2m_c = convert_kelvin_to_celsius(ds["t2m"], offset)
    d2m_c = convert_kelvin_to_celsius(ds["d2m"], offset)
    rh, _ = compute_relative_humidity(t2m_c, d2m_c, RH["magnus_a"], RH["magnus_b"],
                                      RH["max_clip"], RH["citation"])
    assert not np.isnan(rh.values).any()
    # Precip
    tp_mm, _ = convert_precipitation(ds["tp"], 1000.0, -1e-6)
    assert not np.isnan(tp_mm.values).any()


def test_hour_count_3600():
    assert EXPECTED_HOURS == 3600
    # A dataset with the wrong count should be caught by the orchestrator's check
    assert (28 + 31 + 30 + 31 + 30) * 24 == 3600


# ------------------------------------------------------------------
# Snow variables in interim file
# ------------------------------------------------------------------

@pytest.fixture(scope="module")
def interim_ds():
    """Load the interim file if it exists (skip otherwise)."""
    from pathlib import Path
    p = Path("data/interim/era5land_sivas_2025_hourly.nc")
    if not p.exists():
        pytest.skip("Interim file not built yet")
    ds = xr.open_dataset(p)
    yield ds
    ds.close()


def test_snow_variables_present(interim_ds):
    """Interim file must contain renamed snow variables."""
    for var in ["snow_depth", "snow_depth_cm", "snow_cover", "snow_cover_pct"]:
        assert var in interim_ds.data_vars, f"{var} missing from interim file"


def test_snow_depth_units(interim_ds):
    assert interim_ds["snow_depth_cm"].attrs["units"] == "cm"
    assert "water equivalent" not in interim_ds["snow_depth_cm"].attrs.get("long_name", "").lower() \
           or "not water equivalent" in interim_ds["snow_depth_cm"].attrs.get("long_name", "").lower()


def test_snow_cover_units(interim_ds):
    assert interim_ds["snow_cover_pct"].attrs["units"] == "%"


def test_snow_depth_physical_range(interim_ds):
    """Snow depth (cm) should be non-negative and plausible (< 500 cm for Sivas)."""
    vals = interim_ds["snow_depth_cm"].values
    assert float(vals.min()) >= 0.0, "Snow depth has negative values"
    assert float(vals.max()) < 500.0, "Snow depth exceeds 5 m — implausible for Sivas"


def test_snow_cover_range(interim_ds):
    """Snow cover should be 0-100%."""
    vals = interim_ds["snow_cover_pct"].values
    assert float(vals.min()) >= 0.0
    assert float(vals.max()) <= 100.1  # allow tiny float overshoot


def test_snow_grid_matches_t2m(interim_ds):
    """Snow variables must have the same grid as t2m."""
    for var in ["snow_depth_cm", "snow_cover_pct"]:
        assert interim_ds[var].dims == ("time", "latitude", "longitude")
        assert interim_ds[var].shape == interim_ds["t2m"].shape
