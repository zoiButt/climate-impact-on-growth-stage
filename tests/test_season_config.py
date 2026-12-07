"""Tests for season_config() — season-aware date and path computation."""
from src.config.settings import season_config, _pilot_hours


# ------------------------------------------------------------------
# _pilot_hours
# ------------------------------------------------------------------

def test_pilot_hours_2025_non_leap():
    """Feb-Jun 2025 (non-leap): 28+31+30+31+30 = 150 days = 3600 hours."""
    assert _pilot_hours(2025) == 3600


def test_pilot_hours_2016_leap():
    """Feb-Jun 2016 (leap year): 29+31+30+31+30 = 151 days = 3624 hours."""
    assert _pilot_hours(2016) == 3624


def test_pilot_hours_2024_leap():
    """Feb-Jun 2024 (leap year): same day count as 2016."""
    assert _pilot_hours(2024) == 3624


# ------------------------------------------------------------------
# season_config: 2025 backward compatibility
# ------------------------------------------------------------------

def test_season_2025_dates():
    sc = season_config(2025)
    assert sc["pilot_start"] == "2025-02-01T00:00:00"
    assert sc["pilot_end"] == "2025-07-01T00:00:00"
    assert sc["preseason_start"] == "2024-09-01T00:00:00"
    assert sc["preseason_end"] == "2025-02-01T00:00:00"
    assert sc["jan1"] == "2025-01-01"


def test_season_2025_paths_match_original():
    """2025 paths must match the original layout (no year suffix)."""
    sc = season_config(2025)
    assert sc["raw_dir"] == "data/raw/era5_land"
    assert sc["preseason_raw_dir"] == "data/raw/era5_land_preseason"
    assert sc["snow_raw_dir"] == "data/raw/era5_land_snow"
    assert sc["interim_file"] == "data/interim/era5land_sivas_2025_hourly.nc"
    assert sc["processed_dir"] == "data/processed"
    assert sc["figures_dir"] == "outputs/figures"
    assert sc["metrics_dir"] == "outputs/metrics"


def test_season_2025_hours():
    assert season_config(2025)["expected_pilot_hours"] == 3600


# ------------------------------------------------------------------
# season_config: 2016 backtest
# ------------------------------------------------------------------

def test_season_2016_dates():
    sc = season_config(2016)
    assert sc["pilot_start"] == "2016-02-01T00:00:00"
    assert sc["pilot_end"] == "2016-07-01T00:00:00"
    assert sc["preseason_start"] == "2015-09-01T00:00:00"
    assert sc["preseason_end"] == "2016-02-01T00:00:00"
    assert sc["jan1"] == "2016-01-01"


def test_season_2016_paths_have_year_suffix():
    """Non-2025 seasons get year-suffixed directories."""
    sc = season_config(2016)
    assert sc["raw_dir"] == "data/raw/era5_land_2016"
    assert sc["preseason_raw_dir"] == "data/raw/era5_land_preseason_2016"
    assert sc["snow_raw_dir"] == "data/raw/era5_land_snow_2016"
    assert sc["interim_file"] == "data/interim/era5land_sivas_2016_hourly.nc"
    assert sc["processed_dir"] == "data/processed/2016"
    assert sc["figures_dir"] == "outputs/figures/2016"
    assert sc["metrics_dir"] == "outputs/metrics/2016"


def test_season_2016_hours():
    assert season_config(2016)["expected_pilot_hours"] == 3624
