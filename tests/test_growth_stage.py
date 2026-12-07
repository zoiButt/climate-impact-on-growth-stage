"""Tests for Phase 7: growth stage model (GDD and stage assignment).

Tests pure computation functions — no data files needed.
"""
import numpy as np
import pytest

from src.features.growth_stage import (
    accumulate_gdd,
    assign_stage,
    assign_stages_array,
    compute_gdd_daily,
    STAGE_ORDER,
)


# Calibrated thresholds (representative values for testing)
CEREAL_THRESHOLDS = {
    "jointing": 215,
    "booting": 473,
    "heading": 670,
    "flowering": 850,
    "end_of_season": 1082,
}


def test_gdd_never_decreases():
    """Accumulated GDD is monotonically non-decreasing."""
    tmin = np.array([2.0, -3.0, 5.0, 0.0, 8.0, -1.0, 10.0])
    tmax = np.array([12.0, 4.0, 15.0, 6.0, 18.0, 5.0, 20.0])
    daily_gdd = compute_gdd_daily(tmin, tmax, base_temp=0.0)
    cum = accumulate_gdd(daily_gdd, start_index=0)
    diffs = np.diff(cum)
    assert (diffs >= 0).all(), "Cumulative GDD must never decrease"


def test_stages_in_order():
    """Stages must progress forward through the season, never go backward."""
    n_days = 300
    tmin = np.linspace(-5, 15, n_days)
    tmax = tmin + 10
    daily_gdd = compute_gdd_daily(tmin, tmax, base_temp=0.0)
    cum = accumulate_gdd(daily_gdd, start_index=0)
    stages = assign_stages_array(cum, CEREAL_THRESHOLDS)

    stage_indices = [STAGE_ORDER.index(s) for s in stages]
    diffs = np.diff(stage_indices)
    assert (diffs >= 0).all(), "Stages must never go backward"


def test_all_below_base_zero_gdd():
    """If Tmax and Tmin are both below base temp, daily GDD = 0."""
    tmin = np.array([-5.0, -3.0, -8.0, -10.0])
    tmax = np.array([-1.0, -0.5, -2.0, -4.0])
    gdd = compute_gdd_daily(tmin, tmax, base_temp=0.0)
    assert (gdd == 0.0).all(), "GDD must be 0 when all temps below base"


def test_constant_temp_known_gdd():
    """10 days at constant 10 degC = 100 GDD (base 0)."""
    tmin = np.full(10, 10.0)
    tmax = np.full(10, 10.0)
    gdd = compute_gdd_daily(tmin, tmax, base_temp=0.0)
    cum = accumulate_gdd(gdd, start_index=0)
    assert cum[-1] == pytest.approx(100.0)


def test_before_start_zero():
    """GDD before start date must be zero."""
    daily_gdd = np.array([5.0, 10.0, 8.0, 12.0, 7.0])
    cum = accumulate_gdd(daily_gdd, start_index=2)
    assert cum[0] == 0.0
    assert cum[1] == 0.0
    assert cum[2] == pytest.approx(8.0)
    assert cum[3] == pytest.approx(20.0)
    assert cum[4] == pytest.approx(27.0)


def test_stage_at_zero_gdd():
    """GDD=0 -> 'tillering' (default before jointing)."""
    assert assign_stage(0.0, CEREAL_THRESHOLDS) == "tillering"
    # Just below jointing
    assert assign_stage(214.9, CEREAL_THRESHOLDS) == "tillering"
    # At jointing exactly
    assert assign_stage(215.0, CEREAL_THRESHOLDS) == "jointing"


def test_stage_progression():
    """Check specific GDD values map to correct stages."""
    assert assign_stage(300.0, CEREAL_THRESHOLDS) == "jointing"
    assert assign_stage(500.0, CEREAL_THRESHOLDS) == "booting"
    assert assign_stage(700.0, CEREAL_THRESHOLDS) == "heading"
    assert assign_stage(900.0, CEREAL_THRESHOLDS) == "flowering"
    assert assign_stage(1100.0, CEREAL_THRESHOLDS) == "end_of_season"


def test_thresholds_strictly_increasing():
    """Calibrated thresholds must be strictly increasing."""
    vals = list(CEREAL_THRESHOLDS.values())
    for i in range(len(vals) - 1):
        assert vals[i] < vals[i + 1], (
            f"Threshold {list(CEREAL_THRESHOLDS.keys())[i]} ({vals[i]}) "
            f">= {list(CEREAL_THRESHOLDS.keys())[i+1]} ({vals[i+1]})"
        )
