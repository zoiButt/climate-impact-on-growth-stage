import geopandas as gpd
import pytest
from src.config.settings import load_config, project_path
from src.preprocessing.sample_loaders import (load_era5_sample, load_s2_sample, qc_era5_sample,
                                              qc_s2_sample, s2_daily_mean)

SAMPLES = project_path("data/external/samples_2024")
ERA5 = SAMPLES / "Sivas_ERA5Land_May2024_Combined.csv"
S2 = SAMPLES / "Sivas_Sentinel2_NDVI_EVI_2024.csv"


def test_saved_boundaries_have_17_districts_and_full_coverage():
    b = load_config()["aoi"]["boundaries"]
    d = gpd.read_file(project_path(b["districts_file"]))
    p = gpd.read_file(project_path(b["province_file"]))
    assert len(d) == 17 and d["district"].is_unique
    assert "Merkez" in set(d["district"])
    ratio = d.to_crs(6933).union_all().area / p.to_crs(6933).area.iloc[0]
    assert 0.98 < ratio < 1.02
    assert p.crs.to_epsg() == 4326


@pytest.mark.skipif(not ERA5.exists(), reason="2024 ERA5 sample not present")
def test_era5_sample_problems_are_detected():
    r = qc_era5_sample(load_era5_sample(ERA5), "2024-05-01", "2024-06-01")
    assert r["missing_timestamps"] == 24                    # 31 May absent
    assert r["nan_runs"]["t2m_celsius"][0]["hours"] == 240  # 21-30 May t2m empty
    assert r["dewpoint_above_temp_rows"] == 0
    assert r["precip_interpretation"] == "hourly totals"
    assert r["has_coordinates"] is False


@pytest.mark.skipif(not S2.exists(), reason="2024 Sentinel-2 sample not present")
def test_s2_sample_duplicates_collapse_to_one_per_date():
    df = load_s2_sample(S2)
    r = qc_s2_sample(df)
    assert r["out_of_range_rows"] == 0
    daily = s2_daily_mean(df)
    assert len(daily) == r["unique_dates"] == 15
    assert daily["n_scenes"].sum() == len(df)
