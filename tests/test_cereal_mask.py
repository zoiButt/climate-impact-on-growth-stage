"""Tests for Phase 6: cereal mask outputs."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pathlib import Path


@pytest.fixture(scope="module")
def cereal_ds():
    p = Path("data/processed/cereal_cells.nc")
    if not p.exists():
        pytest.skip("cereal_cells.nc not built yet")
    ds = xr.open_dataset(p)
    yield ds
    ds.close()


@pytest.fixture(scope="module")
def interim_ds():
    p = Path("data/interim/era5land_sivas_2025_hourly.nc")
    if not p.exists():
        pytest.skip("Interim file not built yet")
    ds = xr.open_dataset(p)
    yield ds
    ds.close()


@pytest.fixture(scope="module")
def district_df():
    p = Path("data/processed/district_cereal_area.csv")
    if not p.exists():
        pytest.skip("district_cereal_area.csv not built yet")
    return pd.read_csv(p)


def test_cereal_fraction_range(cereal_ds):
    """All cereal fractions must be between 0 and 1."""
    vals = cereal_ds["cereal_fraction"].values
    assert float(np.nanmin(vals)) >= 0.0, "Cereal fraction below 0"
    assert float(np.nanmax(vals)) <= 1.0, "Cereal fraction above 1"


def test_cereal_grid_matches_era5(cereal_ds, interim_ds):
    """Cereal grid must match the ERA5-Land interim grid exactly."""
    np.testing.assert_array_equal(cereal_ds["latitude"].values, interim_ds["latitude"].values)
    np.testing.assert_array_equal(cereal_ds["longitude"].values, interim_ds["longitude"].values)
    assert cereal_ds["cereal_fraction"].shape == (
        interim_ds.sizes["latitude"], interim_ds.sizes["longitude"]
    )


def test_cereal_area_sum_consistent(cereal_ds, district_df):
    """Sum of cell cereal areas inside province ≈ sum of district cereal areas (within 1%).

    Small differences are expected because cells use cell∩province intersections
    while districts use full district polygons.
    """
    cell_total = float(cereal_ds["cereal_area_km2"].values.sum())
    district_total = float(district_df["cereal_area_km2"].sum())
    if district_total == 0 and cell_total == 0:
        return  # both zero is consistent
    rel_diff = abs(cell_total - district_total) / max(cell_total, district_total)
    assert rel_diff < 0.01, (
        f"Cell total ({cell_total:.1f} km²) vs district total ({district_total:.1f} km²) "
        f"differ by {rel_diff*100:.1f}%"
    )


def test_frost_events_have_cereal_columns():
    """frost_events.csv must have cereal columns with no NaN after the join."""
    p = Path("data/processed/frost_events.csv")
    if not p.exists():
        pytest.skip("frost_events.csv not built yet")
    df = pd.read_csv(p)
    for col in ["cereal_fraction", "cereal_area_km2", "cell_row", "cell_col"]:
        assert col in df.columns, f"Missing column: {col}"
    assert df["cereal_fraction"].isna().sum() == 0, "NaN in cereal_fraction"
    assert df["cereal_area_km2"].isna().sum() == 0, "NaN in cereal_area_km2"
