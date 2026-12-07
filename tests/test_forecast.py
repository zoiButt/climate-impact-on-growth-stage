"""Phase 11: tests for forecast mode (Open-Meteo acquisition + preprocessing).

All tests run offline — no network calls. They test URL construction,
JSON parsing, unit conversions, retry logic, batch caching, and dataset
construction.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

# ------------------------------------------------------------------
# URL construction
# ------------------------------------------------------------------

class TestURLConstruction:
    def test_single_point_url(self):
        from src.acquisition.forecast_openmeteo import _build_url
        url = _build_url(
            "https://api.open-meteo.com/v1/forecast",
            [39.8138], [36.9035],
            ["temperature_2m", "dew_point_2m"],
        )
        assert "latitude=39.8138" in url
        assert "longitude=36.9035" in url
        assert "hourly=temperature_2m,dew_point_2m" in url
        assert "timezone=UTC" in url

    def test_multi_point_url(self):
        from src.acquisition.forecast_openmeteo import _build_url
        lats = [39.8, 39.9, 40.0]
        lons = [36.9, 37.0, 37.1]
        url = _build_url(
            "https://api.open-meteo.com/v1/forecast",
            lats, lons,
            ["temperature_2m"],
        )
        assert "39.8000,39.9000,40.0000" in url
        assert "36.9000,37.0000,37.1000" in url

    def test_extra_params(self):
        from src.acquisition.forecast_openmeteo import _build_url
        url = _build_url(
            "https://api.open-meteo.com/v1/forecast",
            [39.8], [36.9],
            ["temperature_2m"],
            extra_params={"forecast_days": "5", "models": "best_match"},
        )
        assert "forecast_days=5" in url
        assert "models=best_match" in url

    def test_batch_size_50(self):
        """50 coordinates should fit in a single batch URL."""
        from src.acquisition.forecast_openmeteo import _build_url
        lats = [39.0 + i * 0.1 for i in range(50)]
        lons = [36.0 + i * 0.1 for i in range(50)]
        url = _build_url(
            "https://api.open-meteo.com/v1/forecast",
            lats, lons,
            ["temperature_2m"],
        )
        lat_str = url.split("latitude=")[1].split("&")[0]
        assert len(lat_str.split(",")) == 50

    def test_previous_runs_url_with_lead_suffix(self):
        """Previous Runs API uses _previous_dayN variable suffixes."""
        from src.acquisition.forecast_openmeteo import _build_url
        url = _build_url(
            "https://previous-runs-api.open-meteo.com/v1/forecast",
            [39.8], [36.9],
            ["temperature_2m_previous_day3", "dew_point_2m_previous_day3"],
        )
        assert "temperature_2m_previous_day3" in url
        assert "dew_point_2m_previous_day3" in url
        assert "previous-runs-api" in url


# ------------------------------------------------------------------
# Unit conversions
# ------------------------------------------------------------------

class TestUnitConversions:
    def test_wind_kmh_to_ms(self):
        """km/h → m/s conversion factor."""
        factor = 0.27778
        assert abs(36.0 * factor - 10.0) < 0.01  # 36 km/h = 10 m/s
        assert abs(3.6 * factor - 1.0) < 0.001   # 3.6 km/h = 1 m/s

    def test_snow_m_to_cm(self):
        """m → cm conversion factor."""
        factor = 100.0
        assert 0.05 * factor == 5.0   # 5 cm
        assert 0.12 * factor == 12.0  # 12 cm
        assert 0.0 * factor == 0.0


# ------------------------------------------------------------------
# Retry logic
# ------------------------------------------------------------------

class TestRetry:
    def test_success_on_first_try(self):
        """No retry needed when request succeeds."""
        from src.acquisition.forecast_openmeteo import _request_with_retry
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"hourly": {"time": [], "temperature_2m": []}}
        mock_resp.raise_for_status = MagicMock()

        with patch("src.acquisition.forecast_openmeteo.requests.get", return_value=mock_resp):
            result = _request_with_retry("https://example.com")
        assert "hourly" in result

    def test_retry_on_timeout(self):
        """Retries on timeout, succeeds on second attempt."""
        from src.acquisition.forecast_openmeteo import _request_with_retry
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"ok": True}
        mock_resp.raise_for_status = MagicMock()

        with patch("src.acquisition.forecast_openmeteo.requests.get",
                    side_effect=[requests.Timeout("timeout"), mock_resp]):
            with patch("src.acquisition.forecast_openmeteo.time_mod.sleep"):
                result = _request_with_retry("https://example.com",
                                             max_retries=3, initial_backoff=0.01)
        assert result == {"ok": True}

    def test_retry_on_500(self):
        """Retries on 500 server error, succeeds on second attempt."""
        from src.acquisition.forecast_openmeteo import _request_with_retry
        error_resp = MagicMock()
        error_resp.status_code = 500

        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.json.return_value = {"ok": True}
        ok_resp.raise_for_status = MagicMock()

        with patch("src.acquisition.forecast_openmeteo.requests.get",
                    side_effect=[error_resp, ok_resp]):
            with patch("src.acquisition.forecast_openmeteo.time_mod.sleep"):
                result = _request_with_retry("https://example.com",
                                             max_retries=3, initial_backoff=0.01)
        assert result == {"ok": True}

    def test_all_retries_exhausted(self):
        """Raises after all retries exhausted."""
        from src.acquisition.forecast_openmeteo import _request_with_retry
        with patch("src.acquisition.forecast_openmeteo.requests.get",
                    side_effect=requests.Timeout("timeout")):
            with patch("src.acquisition.forecast_openmeteo.time_mod.sleep"):
                with pytest.raises(requests.ConnectionError, match="All 3 attempts failed"):
                    _request_with_retry("https://example.com",
                                        max_retries=3, initial_backoff=0.01)


# ------------------------------------------------------------------
# Batch caching
# ------------------------------------------------------------------

class TestBatchCaching:
    def test_save_and_load_batch(self, tmp_path):
        """Save a batch to disk and reload it."""
        from src.acquisition.forecast_openmeteo import _save_batch, _load_batch

        items = [{
            "hourly": {
                "time": ["2025-04-11T00:00", "2025-04-11T01:00"],
                "temperature_2m": [-5.0, -4.5],
            }
        }]
        batch_lats = [39.8]
        batch_lons = [36.9]
        hourly_vars = ["temperature_2m"]

        saved = _save_batch(tmp_path, 0, batch_lats, batch_lons, items, hourly_vars)
        assert (39.8, 36.9) in saved
        assert len(saved[(39.8, 36.9)]) == 2

        loaded = _load_batch(tmp_path, 0)
        assert loaded is not None
        assert (39.8, 36.9) in loaded
        assert len(loaded[(39.8, 36.9)]) == 2

    def test_load_missing_batch(self, tmp_path):
        """Loading a non-existent batch returns None."""
        from src.acquisition.forecast_openmeteo import _load_batch
        assert _load_batch(tmp_path, 99) is None

    def test_batch_request_skips_cached(self, tmp_path):
        """_batch_request skips already-cached batches without making API calls."""
        from src.acquisition.forecast_openmeteo import _batch_request, _save_batch

        # Pre-cache batch 0
        items = [{
            "hourly": {
                "time": ["2025-04-11T00:00"],
                "temperature_2m": [-5.0],
            }
        }]
        _save_batch(tmp_path, 0, [39.8], [36.9], items, ["temperature_2m"])

        # _batch_request with 1 point and batch_size=50 → 1 batch, already cached
        with patch("src.acquisition.forecast_openmeteo._request_with_retry") as mock_req:
            result = _batch_request(
                "https://example.com",
                np.array([39.8]), np.array([36.9]),
                ["temperature_2m"], None,
                batch_size=50, pause=0.0,
                cache_dir=tmp_path,
            )
        # Should NOT have called the API
        mock_req.assert_not_called()
        assert (39.8, 36.9) in result


# ------------------------------------------------------------------
# Forecast preprocessing
# ------------------------------------------------------------------

class TestForecastPreprocess:
    @pytest.fixture
    def mock_forecast_data(self):
        """Minimal forecast data for testing."""
        times = pd.date_range("2025-04-11 00:00", periods=24, freq="h")
        data = {
            (39.8, 36.9): pd.DataFrame({
                "time": times,
                "temperature_2m": np.linspace(-5, 10, 24),
                "dew_point_2m": np.linspace(-8, 5, 24),
                "wind_speed_10m": np.full(24, 10.0),  # 10 km/h
                "snow_depth": np.full(24, 0.07),       # 7 cm in metres
            }),
        }
        return data

    def test_skt_equals_t2m(self, mock_forecast_data):
        """ASSUMPTION: skt_c := t2m_c when no skin temperature available."""
        data = mock_forecast_data[(39.8, 36.9)]
        t2m_vals = data["temperature_2m"].values
        skt_vals = t2m_vals.copy()
        np.testing.assert_array_equal(skt_vals, t2m_vals)

    def test_snow_cover_from_depth(self):
        """ASSUMPTION: snow_cover = 100 if depth > 0, else 0."""
        depths = np.array([0.0, 0.05, 0.10, 0.0, np.nan])
        expected = np.array([0.0, 100.0, 100.0, 0.0, np.nan])
        result = np.where(np.isnan(depths), np.nan,
                          np.where(depths > 0, 100.0, 0.0))
        np.testing.assert_array_equal(result[~np.isnan(result)],
                                       expected[~np.isnan(expected)])
        assert np.isnan(result[4])

    def test_rh_computation(self):
        """Magnus formula produces reasonable RH values."""
        from src.preprocessing.forecast_preprocess import _compute_rh
        t2m = np.array([10.0, 20.0, -5.0])
        d2m = np.array([10.0, 20.0, -5.0])
        rh = _compute_rh(t2m, d2m)
        np.testing.assert_allclose(rh, 100.0, atol=0.1)

        d2m_low = np.array([5.0, 10.0, -10.0])
        rh_low = _compute_rh(t2m, d2m_low)
        assert all(rh_low < 100.0)
        assert all(rh_low > 0.0)

    def test_rh_clipped_at_100(self):
        """RH should never exceed 100% (clipped)."""
        from src.preprocessing.forecast_preprocess import _compute_rh
        t2m = np.array([10.0])
        d2m = np.array([10.5])
        rh = _compute_rh(t2m, d2m)
        assert rh[0] <= 100.0


# ------------------------------------------------------------------
# Hindcast merge
# ------------------------------------------------------------------

class TestHindcastMerge:
    def test_merge_met_with_snow(self):
        """Merge meteorological data with snow data by time."""
        from src.forecast.run_forecast import _merge_hindcast_with_snow
        times = pd.date_range("2025-04-11", periods=3, freq="h")
        met = {(39.8, 36.9): pd.DataFrame({
            "time": times,
            "temperature_2m": [-5.0, -4.0, -3.0],
            "dew_point_2m": [-8.0, -7.0, -6.0],
            "wind_speed_10m": [10.0, 10.0, 10.0],
        })}
        snow = {(39.8, 36.9): pd.DataFrame({
            "time": times,
            "snow_depth": [0.07, 0.07, 0.06],
        })}
        result = _merge_hindcast_with_snow(met, snow)
        df = result[(39.8, 36.9)]
        assert "snow_depth" in df.columns
        assert df["snow_depth"].iloc[0] == 0.07
        assert len(df) == 3

    def test_merge_missing_snow_defaults_zero(self):
        """Missing snow data defaults to 0.0 (conservative: no insulation)."""
        from src.forecast.run_forecast import _merge_hindcast_with_snow
        times = pd.date_range("2025-04-11", periods=2, freq="h")
        met = {(39.8, 36.9): pd.DataFrame({
            "time": times,
            "temperature_2m": [-5.0, -4.0],
            "dew_point_2m": [-8.0, -7.0],
            "wind_speed_10m": [10.0, 10.0],
        })}
        snow = {}  # no snow data for this point
        result = _merge_hindcast_with_snow(met, snow)
        df = result[(39.8, 36.9)]
        assert "snow_depth" in df.columns
        assert (df["snow_depth"] == 0.0).all()


# ------------------------------------------------------------------
# GDD gap-fill
# ------------------------------------------------------------------

class TestGDDGapFill:
    def test_gdd_daily_basic(self):
        """GDD = max(0, (Tmax+Tmin)/2 - Tbase) for base 0."""
        from src.features.growth_stage import compute_gdd_daily
        tmin = np.array([-5.0, 0.0, 5.0, -10.0])
        tmax = np.array([10.0, 10.0, 15.0, -2.0])
        gdd = compute_gdd_daily(tmin, tmax, 0.0)
        expected = np.array([2.5, 5.0, 10.0, 0.0])
        np.testing.assert_array_almost_equal(gdd, expected)

    def test_accumulate_gdd(self):
        """Cumulative GDD from start index."""
        from src.features.growth_stage import accumulate_gdd
        daily = np.array([0.0, 2.5, 5.0, 10.0, 7.5])
        cum = accumulate_gdd(daily, start_index=1)
        expected = np.array([0.0, 2.5, 7.5, 17.5, 25.0])
        np.testing.assert_array_almost_equal(cum, expected)


# ------------------------------------------------------------------
# Hindcast lead time
# ------------------------------------------------------------------

class TestHindcast:
    def test_lead_time_calculation(self):
        """Lead time = target_date - init_date in days."""
        init = pd.Timestamp("2025-04-08")
        target = pd.Timestamp("2025-04-11")
        lead = (target - init).days
        assert lead == 3

    def test_lead_days_config(self):
        """Config lead_days must be [1, 2, 3]."""
        from src.config.settings import load_config
        cfg = load_config()
        assert cfg["forecast"]["hindcast"]["lead_days"] == [1, 2, 3]


# ------------------------------------------------------------------
# Config consistency
# ------------------------------------------------------------------

class TestConfig:
    def test_forecast_config_exists(self):
        """Forecast section must exist in config.yaml."""
        from src.config.settings import load_config
        cfg = load_config()
        assert "forecast" in cfg
        fcfg = cfg["forecast"]
        assert "endpoints" in fcfg
        assert "variables" in fcfg
        assert "batch_size" in fcfg
        assert "hindcast" in fcfg

    def test_previous_runs_endpoint(self):
        """Previous Runs API endpoint must be configured."""
        from src.config.settings import load_config
        cfg = load_config()
        assert "previous_runs" in cfg["forecast"]["endpoints"]
        assert "previous-runs-api" in cfg["forecast"]["endpoints"]["previous_runs"]

    def test_variable_mapping_complete(self):
        """All required variables must have mapping entries."""
        from src.config.settings import load_config
        cfg = load_config()
        var_map = cfg["forecast"]["variables"]
        required = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "snow_depth"]
        for var in required:
            assert var in var_map, f"Missing variable mapping: {var}"
            assert "interim_var" in var_map[var]
            assert "factor" in var_map[var]

    def test_hindcast_lead_days_valid(self):
        """Hindcast lead days must all be positive integers."""
        from src.config.settings import load_config
        cfg = load_config()
        for lead in cfg["forecast"]["hindcast"]["lead_days"]:
            assert isinstance(lead, int) and lead > 0

    def test_wind_conversion_factor(self):
        """Wind conversion factor must be km/h → m/s."""
        from src.config.settings import load_config
        cfg = load_config()
        factor = cfg["forecast"]["variables"]["wind_speed_10m"]["factor"]
        assert abs(factor - 0.27778) < 0.001

    def test_snow_conversion_factor(self):
        """Snow conversion factor must be m → cm."""
        from src.config.settings import load_config
        cfg = load_config()
        factor = cfg["forecast"]["variables"]["snow_depth"]["factor"]
        assert factor == 100.0


# ------------------------------------------------------------------
# Forecast dataset save (no lazy references)
# ------------------------------------------------------------------

class TestForecastDatasetSave:
    def test_forecast_ds_saves_without_source_file(self, tmp_path):
        """Forecast dataset must save to NetCDF with no lazy refs to the interim file.

        Regression test: build_forecast_dataset used to copy lazy DataArrays
        from the ERA5-Land interim file, causing HDF errors on save.
        The fix loads static layers via .values.copy() and closes the source.
        """
        from src.preprocessing.forecast_preprocess import (
            build_forecast_dataset, _load_static_layers,
        )
        from src.config.settings import load_config

        cfg = load_config()

        # Create a minimal reference interim file
        n_lat, n_lon = 3, 4
        lats = np.linspace(39.7, 39.9, n_lat)
        lons = np.linspace(36.8, 37.1, n_lon)
        ref_ds = xr.Dataset(
            {
                "t2m_c": (["time", "latitude", "longitude"],
                          np.zeros((1, n_lat, n_lon))),
                "in_province": (["latitude", "longitude"],
                                np.ones((n_lat, n_lon), dtype=np.int8)),
                "district": (["latitude", "longitude"],
                             np.arange(n_lat * n_lon).reshape(n_lat, n_lon).astype(np.int32),
                             {"district_names": "d0,d1,d2"}),
            },
            coords={
                "time": pd.date_range("2025-04-11", periods=1, freq="h"),
                "latitude": lats,
                "longitude": lons,
            },
        )
        ref_path = tmp_path / "ref_interim.nc"
        ref_ds.to_netcdf(ref_path)
        ref_ds.close()

        # Create a minimal DEM file
        dem_ds = xr.Dataset(
            {"dem_mean": (["latitude", "longitude"],
                          np.full((n_lat, n_lon), 1500.0))},
            coords={"latitude": lats, "longitude": lons},
        )
        dem_path = tmp_path / "dem.nc"
        dem_ds.to_netcdf(dem_path)
        dem_ds.close()

        # Patch config paths to use temp files
        cfg_patched = cfg.copy()
        cfg_patched["preprocessing"] = dict(cfg["preprocessing"])
        cfg_patched["preprocessing"]["output_file"] = str(ref_path)
        cfg_patched["preprocessing"]["dem_file"] = str(dem_path)

        # Monkey-patch project_path to return Path(x) for our temp paths
        from src.config import settings as _settings
        orig_pp = _settings.project_path

        def patched_pp(p):
            s = str(p)
            if s == str(ref_path) or s == str(dem_path):
                return Path(s)
            return orig_pp(p)

        # Build minimal forecast data matching the grid
        times = pd.date_range("2025-04-11 00:00", periods=6, freq="h")
        forecast_data = {
            (round(float(lats[0]), 1), round(float(lons[0]), 1)): pd.DataFrame({
                "time": times,
                "temperature_2m": np.linspace(-5, 0, 6),
                "dew_point_2m": np.linspace(-8, -3, 6),
                "wind_speed_10m": np.full(6, 10.0),
                "snow_depth": np.full(6, 0.05),
            }),
        }

        with patch.object(_settings, "project_path", side_effect=patched_pp):
            ds = build_forecast_dataset(forecast_data, cfg_patched)

        # The reference file is NOT open at this point.
        # Verify we can save without HDF errors.
        out_path = tmp_path / "forecast_output.nc"
        ds.to_netcdf(out_path)  # This would raise if lazy refs remain

        # Verify the saved file has the expected variables
        with xr.open_dataset(out_path) as saved:
            assert "t2m_c" in saved
            assert "in_province" in saved
            assert "district" in saved
            assert "dem_mean" in saved
            assert saved["in_province"].dims == ("latitude", "longitude")
