"""Tests for Phase 8: Sentinel-2 NDVI and phenology outputs."""
import numpy as np
import geopandas as gpd
import pandas as pd
import pytest
from pathlib import Path


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture(scope="module")
def ndvi_df():
    p = Path("data/processed/sentinel2_ndvi_district.csv")
    if not p.exists():
        pytest.skip("sentinel2_ndvi_district.csv not built yet")
    return pd.read_csv(p)


@pytest.fixture(scope="module")
def pheno_df():
    p = Path("data/processed/ndvi_phenology.csv")
    if not p.exists():
        pytest.skip("ndvi_phenology.csv not built yet")
    return pd.read_csv(p)


@pytest.fixture(scope="module")
def cereal_check_df():
    p = Path("data/processed/cereal_check_2025.csv")
    if not p.exists():
        pytest.skip("cereal_check_2025.csv not built yet")
    return pd.read_csv(p)


# ------------------------------------------------------------------
# NDVI time series tests
# ------------------------------------------------------------------

def test_no_nan_rows(ndvi_df):
    """No NaN values in kept rows (dropped by pipeline)."""
    assert ndvi_df["ndvi_mean"].isna().sum() == 0, "NaN in ndvi_mean after filtering"


def test_ndvi_range(ndvi_df):
    """NDVI must be in [-1, 1]."""
    assert ndvi_df["ndvi_mean"].min() >= -1.0, f"NDVI below -1: {ndvi_df['ndvi_mean'].min()}"
    assert ndvi_df["ndvi_mean"].max() <= 1.0, f"NDVI above 1: {ndvi_df['ndvi_mean'].max()}"


def test_no_duplicate_date_district(ndvi_df):
    """No duplicate (date, district) combinations."""
    dupes = ndvi_df.duplicated(subset=["date", "district"])
    assert dupes.sum() == 0, f"{dupes.sum()} duplicate (date, district) rows"


def test_clear_share_above_threshold(ndvi_df):
    """All kept rows must have clear_share >= configured minimum."""
    from src.config.settings import load_config
    cfg = load_config()
    min_share = cfg["sentinel2"]["min_clear_share"]
    below = ndvi_df[ndvi_df["clear_share"] < min_share]
    assert len(below) == 0, (
        f"{len(below)} rows with clear_share < {min_share}"
    )


# ------------------------------------------------------------------
# Phenology tests
# ------------------------------------------------------------------

def test_phenology_dates_ordered(pheno_df):
    """Where all four dates exist, they must be ordered:
    greenup < peak < senescence < end_of_season."""
    for _, row in pheno_df.iterrows():
        dates = []
        for col in ["greenup_date", "peak_date", "senescence_date", "end_of_season_date"]:
            val = row.get(col)
            if pd.notna(val):
                dates.append((col, pd.Timestamp(val)))
        # Check pairwise ordering
        for i in range(len(dates) - 1):
            assert dates[i][1] <= dates[i + 1][1], (
                f"District {row['district']}: {dates[i][0]} ({dates[i][1]}) "
                f"> {dates[i + 1][0]} ({dates[i + 1][1]})"
            )


def test_phenology_has_all_districts(ndvi_df, pheno_df):
    """Every district with enough observations should have phenology."""
    ndvi_counts = ndvi_df.groupby("district").size()
    districts_with_data = set(ndvi_counts[ndvi_counts >= 5].index)
    pheno_districts = set(pheno_df["district"])
    missing = districts_with_data - pheno_districts
    assert len(missing) == 0, f"Districts missing from phenology: {missing}"


def test_cereal_check_has_17_districts(cereal_check_df):
    """Cereal check must cover all 17 Sivas districts."""
    assert cereal_check_df["district"].nunique() == 17, (
        f"Expected 17 districts, got {cereal_check_df['district'].nunique()}"
    )


def test_cereal_check_kept_share_range(cereal_check_df):
    """Kept share must be in [0, 1]."""
    assert cereal_check_df["kept_share"].min() >= 0.0
    assert cereal_check_df["kept_share"].max() <= 1.0


def test_cereal_check_kept_le_total(cereal_check_df):
    """2025 kept pixel count must not exceed 2021 total for any district."""
    violations = cereal_check_df[
        cereal_check_df["cereal_pixels_2025"] > cereal_check_df["cereal_pixels_2021"]
    ]
    assert len(violations) == 0, (
        f"{len(violations)} district(s) have kept > total:\n"
        + violations[["district", "cereal_pixels_2025", "cereal_pixels_2021"]].to_string()
    )


# ------------------------------------------------------------------
# Pure function tests (no data files needed)
# ------------------------------------------------------------------

def test_smooth_series():
    """Savitzky-Golay smoothing produces same-length output."""
    from src.features.ndvi_phenology import smooth_series
    vals = np.array([0.1, 0.15, 0.3, 0.5, 0.6, 0.55, 0.4, 0.2, 0.1])
    cfg = {"smoothing_method": "savgol", "savgol_window": 5, "savgol_polyorder": 2}
    result = smooth_series(vals, cfg)
    assert len(result) == len(vals)
    assert not np.any(np.isnan(result))


def test_detect_greenup():
    """Green-up detection finds threshold crossing."""
    from src.features.ndvi_phenology import detect_greenup
    dates = np.array(["2025-02-01", "2025-03-01", "2025-04-01", "2025-05-01"])
    ndvi = np.array([0.1, 0.2, 0.3, 0.5])
    result = detect_greenup(dates, ndvi, 0.25)
    assert result == "2025-04-01"


def test_detect_peak():
    """Peak detection finds maximum."""
    from src.features.ndvi_phenology import detect_peak
    dates = np.array(["2025-03-01", "2025-04-01", "2025-05-01", "2025-06-01"])
    ndvi = np.array([0.3, 0.5, 0.7, 0.4])
    result = detect_peak(dates, ndvi)
    assert result == "2025-05-01"


# ------------------------------------------------------------------
# Mocked EE tests (no credentials needed)
# ------------------------------------------------------------------

def test_per_date_reduction_uses_asset(monkeypatch):
    """Per-date reduction must load the cereal mask from the EE asset,
    not recompute it from scratch."""
    from unittest.mock import MagicMock, patch, call

    # We test `run()` logic: when asset exists, it calls
    # load_cereal_mask_from_asset() and never calls build_cereal_mask_2025().
    from src.acquisition import sentinel2_ndvi as mod

    # Mock ee module
    mock_ee = MagicMock()
    monkeypatch.setattr(mod, "ee", mock_ee)

    # _asset_exists returns True → asset already exists
    monkeypatch.setattr(mod, "_asset_exists", lambda asset_id: True)

    # Track whether load vs build was called
    load_calls = []
    build_calls = []

    def mock_load(asset_id):
        load_calls.append(asset_id)
        return MagicMock(name="cereal_from_asset")

    def mock_build(*args, **kwargs):
        build_calls.append(True)
        return MagicMock(), MagicMock(), MagicMock()

    monkeypatch.setattr(mod, "load_cereal_mask_from_asset", mock_load)
    monkeypatch.setattr(mod, "build_cereal_mask_2025", mock_build)

    # Mock everything else that run() calls so it doesn't hit real EE
    monkeypatch.setattr(mod, "load_boundaries", lambda: (MagicMock(), _fake_gdf()))
    monkeypatch.setattr(mod, "_build_district_fc", lambda gdf: MagicMock())
    monkeypatch.setattr(mod, "_get_cereal_mask_2021", lambda cfg: MagicMock())
    monkeypatch.setattr(mod, "download_cereal_check_tif", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "compute_cereal_check_stats", lambda *a, **kw: _fake_check_df())
    monkeypatch.setattr(mod, "_get_s2_collection", lambda cfg, aoi: MagicMock())

    # Mock the S2 date list to be empty (skip per-date loop)
    mock_ic = MagicMock()
    mock_ic.aggregate_array.return_value.map.return_value.distinct.return_value.getInfo.return_value = []
    monkeypatch.setattr(mod, "_get_s2_collection", lambda cfg, aoi: mock_ic)

    # Mock config
    fake_cfg = _fake_config()
    monkeypatch.setattr(mod, "load_config", lambda: fake_cfg)
    monkeypatch.setattr(mod, "project_path", lambda p: Path("/tmp/fake") / p)

    # Ensure dest files "don't exist" so run() proceeds
    monkeypatch.setattr(Path, "exists", lambda self: False)

    # Run
    try:
        mod.run("fake-project", overwrite=False)
    except Exception:
        pass  # We only care about which mask functions were called

    # Assertions
    assert len(load_calls) == 1, f"Expected load_cereal_mask_from_asset called once, got {len(load_calls)}"
    assert len(build_calls) == 0, "build_cereal_mask_2025 should NOT be called when asset exists"
    assert "sivas_cereal_mask_2025" in load_calls[0]


def _fake_gdf():
    """Minimal GeoDataFrame for mocked tests."""
    from shapely.geometry import box
    gdf = gpd.GeoDataFrame(
        {"district": ["TestDistrict"], "geometry": [box(36, 39, 37, 40)]},
        crs="EPSG:4326",
    )
    return gdf


def _fake_check_df():
    return pd.DataFrame([{
        "district": "TestDistrict",
        "cereal_pixels_2021": 100,
        "cereal_pixels_2025": 80,
        "kept_share": 0.80,
    }])


def _fake_config():
    return {
        "sentinel2": {
            "sr_collection": "COPERNICUS/S2_SR_HARMONIZED",
            "cloud_score_collection": "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED",
            "cloud_score_band": "cs_cdf",
            "cloud_score_threshold": 0.60,
            "scl_band": "SCL",
            "scl_snow_value": 11,
            "nir_band": "B8",
            "red_band": "B4",
            "blue_band": "B2",
            "start": "2024-09-01",
            "end": "2025-09-01",
            "reduce_scale_m": 100,
            "min_clear_share": 0.30,
            "output_csv": "data/processed/sentinel2_ndvi_district.csv",
            "ndvi_table_asset": "projects/{EE_PROJECT}/assets/sivas_s2_ndvi_district_v2",
            "cereal_check": {
                "enabled": True,
                "peak_ndvi_min": 0.35,
                "peak_start": "2025-04-15",
                "peak_end": "2025-07-15",
                "late_start": "2025-08-01",
                "late_end": "2025-08-31",
                "decline_from_peak": 0.15,
                "output_tif": "data/external/sivas_cereal_check_2025_100m.tif",
                "output_csv": "data/processed/cereal_check_2025.csv",
                "asset_id": "projects/{EE_PROJECT}/assets/sivas_cereal_mask_2025_v2",
            },
            "phenology_csv": "data/processed/ndvi_phenology.csv",
        },
        "cereal_mask": {
            "ee_collection": "ESA/WorldCereal/2021/MODELS/v100",
            "product": "wintercereals",
            "band": "classification",
            "cereal_value": 100,
        },
    }
