import ast
import inspect
import textwrap

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.acquisition.era5_land_ee import (expected_hours, month_windows, snap_window, tidy, validate)
from src.config.settings import load_config

ERA5_NATIVE = [0.1, 0.0, -180.05, 0.0, -0.1, 90.05]  # GEE ERA5-Land pixel grid


def test_month_windows_cover_pilot_exactly():
    cfg = load_config()["era5_land"]
    w = month_windows(cfg["pilot_start"], cfg["pilot_end"])
    assert [a.strftime("%Y-%m") for a, _ in w] == ["2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]
    assert w[0][0] == pd.Timestamp("2025-02-01", tz="UTC")
    assert w[-1][1] == pd.Timestamp("2025-07-01", tz="UTC")          # 30 June is included
    assert sum(expected_hours(a, b) for a, b in w) == (28 + 31 + 30 + 31 + 30) * 24


def test_snap_window_lands_on_native_pixel_edges():
    bounds = (35.75, 38.44, 38.87, 40.65)  # Sivas + 0.1 deg buffer
    g = snap_window(bounds, ERA5_NATIVE)
    sx, _, ox, _, sy, oy = g["crs_transform"]
    w, h = g["shape_2d"]
    # origin must be a native pixel edge (x.x5)
    assert abs(((ox + 180.05) / 0.1) - round((ox + 180.05) / 0.1)) < 1e-6
    assert abs(((90.05 - oy) / 0.1) - round((90.05 - oy) / 0.1)) < 1e-6
    # grid must fully cover the bounds
    assert ox <= bounds[0] and ox + w * sx >= bounds[2]
    assert oy >= bounds[3] and oy + h * sy <= bounds[1]
    assert w <= 33 and h <= 24  # no runaway window


def _fake_xee_month(start="2025-04-01", hours=720, ny=4, nx=5, seed=0):
    """Mimic what xee returns: dims (time, y, x), Earth Engine band names, raw units."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=hours, freq="h")
    shape = (hours, ny, nx)
    base = 278 + 8 * np.sin(np.arange(hours) / 24 * 2 * np.pi)[:, None, None]
    data = {
        "temperature_2m": base + rng.normal(0, 1, shape),
        "dewpoint_temperature_2m": base - 4 + rng.normal(0, 1, shape),
        "skin_temperature": base - 1 + rng.normal(0, 1, shape),
        "soil_temperature_level_1": base + 2 + rng.normal(0, 0.3, shape),
        "volumetric_soil_water_layer_1": 0.3 + rng.normal(0, 0.01, shape),
        "u_component_of_wind_10m": rng.normal(0, 2, shape),
        "v_component_of_wind_10m": rng.normal(0, 2, shape),
        "total_precipitation_hourly": np.clip(rng.normal(0, 2e-4, shape), 0, None),
    }
    return xr.Dataset({k: (("time", "y", "x"), v) for k, v in data.items()},
                      coords={"time": t, "y": 39.0 + 0.1 * np.arange(ny), "x": 36.0 + 0.1 * np.arange(nx)})


def _tidy(ds):
    v = load_config()["era5_land"]["variables"]
    return tidy(ds, {x["band"]: k for k, x in v.items()}, {k: x["units"] for k, x in v.items()})


def test_tidy_renames_and_orders():
    ds = _tidy(_fake_xee_month())
    assert list(ds.dims) == ["time", "latitude", "longitude"]
    assert set(ds.data_vars) == {"t2m", "d2m", "skt", "stl1", "swvl1", "u10", "v10", "tp"}
    assert ds.latitude.values[0] > ds.latitude.values[-1]  # north first
    assert ds["t2m"].attrs["units"] == "K"


def test_validate_passes_complete_month():
    a, b = pd.Timestamp("2025-04-01", tz="UTC"), pd.Timestamp("2025-05-01", tz="UTC")
    r = validate(_tidy(_fake_xee_month()), a, b, ["t2m", "d2m", "skt", "stl1", "swvl1", "u10", "v10", "tp"])
    assert r["time_steps"] == 720


def test_validate_catches_missing_last_day():
    """The exact bug in the 2024 sample: an exclusive end date dropping the last day."""
    a, b = pd.Timestamp("2025-04-01", tz="UTC"), pd.Timestamp("2025-05-01", tz="UTC")
    with pytest.raises(ValueError, match="696 time steps"):
        validate(_tidy(_fake_xee_month(hours=696)), a, b, ["t2m"])


def test_validate_catches_celsius_instead_of_kelvin():
    a, b = pd.Timestamp("2025-04-01", tz="UTC"), pd.Timestamp("2025-05-01", tz="UTC")
    ds = _tidy(_fake_xee_month())
    ds["t2m"] = ds["t2m"] - 273.15
    with pytest.raises(ValueError, match="check units"):
        validate(ds, a, b, ["t2m"])


def test_validate_catches_mostly_empty_variable():
    a, b = pd.Timestamp("2025-04-01", tz="UTC"), pd.Timestamp("2025-05-01", tz="UTC")
    ds = _tidy(_fake_xee_month())
    ds["t2m"][:500] = np.nan   # like the 10-day t2m hole in the 2024 sample, but bigger
    with pytest.raises(ValueError, match="NaN"):
        validate(ds, a, b, ["t2m"])


def _xr_open_dataset_kwargs_in_source(module_path: str) -> list[set[str]]:
    """Parse a module's source and return the keyword arg names for each
    ``xr.open_dataset(...)`` call that uses ``engine="ee"``."""
    source = inspect.getsource(__import__(module_path, fromlist=["_"]))
    tree = ast.parse(textwrap.dedent(source))
    results = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # Match xr.open_dataset(...)
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "open_dataset":
            kw_names = {k.arg for k in node.keywords if k.arg is not None}
            if "engine" in kw_names:
                results.append(kw_names)
    return results


@pytest.mark.parametrize("module", [
    "src.acquisition.era5_land_ee",
    "src.acquisition.era5_land_snow",
    "src.acquisition.era5_land_preseason",
])
def test_xr_open_dataset_uses_correct_xee_kwargs(module):
    """Every xr.open_dataset(engine='ee') call must use 'crs' and NOT 'shape'.

    The xee backend expects shape_2d (via **grid from snap_window), not 'shape'.
    This test prevents the TypeError regression.
    """
    calls = _xr_open_dataset_kwargs_in_source(module)
    assert len(calls) > 0, f"No xr.open_dataset(engine=...) calls found in {module}"
    for kw_names in calls:
        assert "crs" in kw_names, f"{module}: missing 'crs' kwarg"
        assert "shape" not in kw_names, (
            f"{module}: uses 'shape' instead of 'shape_2d' (via **grid)"
        )
