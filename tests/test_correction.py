"""Tests for Phase 14: ML correction of ERA5-Land night minimum temperature.

Tests pure computation functions only — no EE or meteostat calls.
"""
import numpy as np
import pandas as pd
import pytest

from src.correction.station_data import (
    _night_hours_in_window,
    assign_night_date,
    compute_night_minima,
)
from src.acquisition.era5_station_ee import (
    _rh_from_t_d,
    _ws_from_uv,
    compute_night_features,
)
from src.correction.train_models import (
    NoCorrection,
    ConstantBias,
    _metrics,
)


# ------------------------------------------------------------------
# station_data: night window helpers
# ------------------------------------------------------------------

class TestNightWindowHelpers:

    def test_night_hours_18_to_09(self):
        """18:00–09:00 = 15 hours."""
        assert _night_hours_in_window(18, 9) == 15

    def test_night_hours_20_to_06(self):
        """20:00–06:00 = 10 hours."""
        assert _night_hours_in_window(20, 6) == 10

    def test_night_hours_same_day(self):
        """09:00–18:00 = 9 hours (same day, no midnight crossing)."""
        assert _night_hours_in_window(9, 18) == 9


class TestAssignNightDate:

    def test_evening_hour_same_date(self):
        """21:00 on April 10 → night of April 10."""
        ts = pd.Timestamp("2025-04-10 21:00", tz="Europe/Istanbul")
        result = assign_night_date(ts, 18, 9)
        assert result == pd.Timestamp("2025-04-10", tz="Europe/Istanbul")

    def test_morning_hour_previous_date(self):
        """03:00 on April 11 → night of April 10."""
        ts = pd.Timestamp("2025-04-11 03:00", tz="Europe/Istanbul")
        result = assign_night_date(ts, 18, 9)
        assert result == pd.Timestamp("2025-04-10", tz="Europe/Istanbul")

    def test_outside_window_returns_none(self):
        """12:00 (noon) is outside the 18–09 window."""
        ts = pd.Timestamp("2025-04-10 12:00", tz="Europe/Istanbul")
        result = assign_night_date(ts, 18, 9)
        assert result is None

    def test_boundary_start(self):
        """18:00 is the first hour of the night window."""
        ts = pd.Timestamp("2025-04-10 18:00", tz="Europe/Istanbul")
        result = assign_night_date(ts, 18, 9)
        assert result is not None

    def test_boundary_end_excluded(self):
        """09:00 is NOT in the night window (end exclusive: 0 <= h < 9)."""
        ts = pd.Timestamp("2025-04-11 09:00", tz="Europe/Istanbul")
        result = assign_night_date(ts, 18, 9)
        assert result is None


# ------------------------------------------------------------------
# station_data: compute_night_minima
# ------------------------------------------------------------------

class TestComputeNightMinima:

    def _make_hourly(self, n_hours: int = 15, min_temp: float = -5.0):
        """Create a simple hourly DataFrame spanning one night."""
        # 15 hours: 18:00 UTC Apr 10 to 08:00 UTC Apr 11
        # (In permanent UTC+3 era, local = UTC+3)
        times = pd.date_range("2020-04-10 15:00", periods=n_hours, freq="h", tz="UTC")
        temps = np.linspace(2.0, min_temp, n_hours // 2 + 1).tolist()
        temps += np.linspace(min_temp, 0.0, n_hours - len(temps)).tolist()
        return pd.DataFrame({"temp": temps[:n_hours]}, index=times)

    def test_one_night_full_coverage(self):
        df = self._make_hourly(15, -5.0)
        result, n_total, n_dropped = compute_night_minima(df, 18, 9, 12)
        assert len(result) == 1
        assert result.iloc[0]["station_min_c"] == pytest.approx(-5.0, abs=0.5)
        assert n_dropped == 0

    def test_insufficient_hours_dropped(self):
        """Night with <12 hours should be dropped."""
        df = self._make_hourly(10, -5.0)
        result, n_total, n_dropped = compute_night_minima(df, 18, 9, 12)
        assert len(result) == 0
        assert n_dropped == 1

    def test_empty_dataframe(self):
        result, n_total, n_dropped = compute_night_minima(
            pd.DataFrame(), 18, 9, 12)
        assert result.empty
        assert n_total == 0


# ------------------------------------------------------------------
# era5_station_ee: derived variable helpers
# ------------------------------------------------------------------

class TestDerivedVariables:

    def test_rh_at_dewpoint_equals_temp(self):
        """When d2m == t2m, RH should be 100%."""
        assert _rh_from_t_d(10.0, 10.0) == pytest.approx(100.0, abs=0.1)

    def test_rh_dry_air(self):
        """Large t2m–d2m spread → low RH."""
        rh = _rh_from_t_d(20.0, -10.0)
        assert rh < 20.0

    def test_rh_clipped(self):
        """RH should never exceed 100%."""
        assert _rh_from_t_d(5.0, 5.0) <= 100.0

    def test_wind_speed(self):
        assert _ws_from_uv(3.0, 4.0) == pytest.approx(5.0)
        assert _ws_from_uv(0.0, 0.0) == pytest.approx(0.0)


# ------------------------------------------------------------------
# era5_station_ee: compute_night_features
# ------------------------------------------------------------------

class TestComputeNightFeatures:

    def _make_era5_hourly(self, n_hours: int = 15, t2m_min: float = -5.0):
        """Create ERA5-like hourly data for one night."""
        times = pd.date_range("2020-04-10 15:00", periods=n_hours, freq="h", tz="UTC")
        temps = np.linspace(2.0, t2m_min, n_hours // 2 + 1).tolist()
        temps += np.linspace(t2m_min, 0.0, n_hours - len(temps)).tolist()
        temps = temps[:n_hours]
        return pd.DataFrame({
            "t2m_c": temps,
            "skt_c": [t - 1 for t in temps],
            "d2m_c": [t - 3 for t in temps],
            "u10": [2.0] * n_hours,
            "v10": [1.5] * n_hours,
            "snow_depth_cm": [5.0] * n_hours,
            "dem_mean": [1597.0] * n_hours,
        }, index=times)

    def test_produces_one_night(self):
        df = self._make_era5_hourly(15, -5.0)
        result = compute_night_features(df, 18, 9, 12)
        assert len(result) == 1

    def test_features_present(self):
        df = self._make_era5_hourly(15, -5.0)
        result = compute_night_features(df, 18, 9, 12)
        row = result.iloc[0]
        assert "t2m_min_c" in result.columns
        assert "skt_min_c" in result.columns
        assert "ws10_mean" in result.columns
        assert "snow_depth_cm" in result.columns
        assert "dem_mean" in result.columns
        assert "doy" in result.columns
        assert "hour_of_min" in result.columns

    def test_min_hours_filter(self):
        """ERA5 night with <12 hours should produce no features."""
        df = self._make_era5_hourly(10, -5.0)
        result = compute_night_features(df, 18, 9, 12)
        assert len(result) == 0


# ------------------------------------------------------------------
# train_models: metrics
# ------------------------------------------------------------------

class TestMetrics:

    def test_perfect_prediction(self):
        y = np.array([-5.0, -3.0, 0.0, 2.0])
        m = _metrics(y, y, cold_threshold=-2.0, coldest_pct=25)
        assert m["mae"] == 0.0
        assert m["rmse"] == 0.0
        assert m["bias"] == 0.0

    def test_constant_bias(self):
        y_true = np.array([-5.0, -3.0, 0.0, 2.0])
        y_pred = y_true + 2.0  # warm bias of 2°C
        m = _metrics(y_true, y_pred, cold_threshold=-2.0, coldest_pct=25)
        assert m["mae"] == pytest.approx(2.0)
        assert m["bias"] == pytest.approx(2.0)

    def test_cold_night_subset(self):
        y_true = np.array([-10.0, -5.0, -1.0, 3.0])
        y_pred = np.array([-7.0, -3.0, -1.0, 3.0])  # bias only on cold nights
        m = _metrics(y_true, y_pred, cold_threshold=-2.0)
        assert m["n_cold"] == 2
        assert m["mae_cold"] == pytest.approx(2.5)  # (3 + 2) / 2


# ------------------------------------------------------------------
# train_models: baseline models
# ------------------------------------------------------------------

class TestBaselineModels:

    def test_no_correction(self):
        model = NoCorrection()
        X = pd.DataFrame({"t2m_min_c": [-5.0, -3.0, 0.0]})
        y = pd.Series([-7.0, -4.0, -1.0])
        model.fit(X, y)
        pred = model.predict(X)
        np.testing.assert_array_equal(pred, [-5.0, -3.0, 0.0])

    def test_constant_bias(self):
        model = ConstantBias()
        X = pd.DataFrame({"t2m_min_c": [-5.0, -3.0, 0.0]})
        y = pd.Series([-7.0, -5.0, -2.0])
        # ERA5 is 2°C warmer on average
        model.fit(X, y)
        assert model.bias_ == pytest.approx(2.0)
        pred = model.predict(X)
        np.testing.assert_allclose(pred, [-7.0, -5.0, -2.0])
