"""Tests for Phase 9: frost risk score (pure computation functions)."""
import numpy as np
import pandas as pd
import pytest

from src.models.frost_risk import (
    RISK_LEVELS,
    apply_snow_rule,
    assign_night_id,
    build_reason,
    classify_baseline_a,
    classify_risk,
    get_stage_critical_temp,
)


# K-State C-646 thresholds (exact stage names from publication)
C646_THRESHOLDS = {
    "tillering": -11.0,
    "jointing": -4.4,
    "boot": -2.2,
    "heading": -1.1,
    "flowering": -1.1,
}

STAGE_TO_C646 = {
    "tillering": "tillering",
    "jointing": "jointing",
    "booting": "boot",
    "heading": "heading",
    "flowering": "flowering",
    "end_of_season": None,
}


# ------------------------------------------------------------------
# classify_risk
# ------------------------------------------------------------------

def test_no_cereal_no_risk():
    """Cell with no cereal fraction should never produce risk (handled upstream),
    but classify_risk with 0 hours below crit → none_no_exceedance."""
    assert classify_risk(-20.0, 0, -11.0, 2.0, 2) == "none_no_exceedance"


def test_no_frost_no_risk():
    """Temperature above critical → hours_below_crit = 0 → none_no_exceedance."""
    assert classify_risk(-5.0, 0, -11.0, 2.0, 2) == "none_no_exceedance"


def test_high_risk():
    """Deep exceedance (>2°C) + long duration (≥2h) → high."""
    assert classify_risk(-20.0, 5, -11.0, 2.0, 2) == "high"


def test_moderate_deep_short():
    """>2°C exceedance but <2h → moderate."""
    assert classify_risk(-20.0, 1, -11.0, 2.0, 2) == "moderate"


def test_moderate_shallow_long():
    """≤2°C exceedance but ≥2h → moderate."""
    assert classify_risk(-12.5, 3, -11.0, 2.0, 2) == "moderate"


def test_low_risk():
    """≤2°C exceedance AND <2h → low."""
    assert classify_risk(-12.0, 1, -11.0, 2.0, 2) == "low"


def test_colder_never_lowers_risk():
    """Making temperature colder must never reduce the risk class."""
    for crit in [-11.0, -4.4, -2.2, -1.1]:
        for hours in [1, 2, 5]:
            prev_risk_idx = -1
            for t2m in [crit - 0.5, crit - 1.5, crit - 2.5, crit - 5.0, crit - 10.0]:
                risk = classify_risk(t2m, hours, crit, 2.0, 2)
                risk_idx = RISK_LEVELS.index(risk)
                assert risk_idx >= prev_risk_idx, (
                    f"Colder temp {t2m} lowered risk: "
                    f"{RISK_LEVELS[prev_risk_idx]} → {risk} "
                    f"(crit={crit}, hours={hours})"
                )
                prev_risk_idx = risk_idx


def test_longer_never_lowers_risk():
    """Adding more hours must never reduce the risk class."""
    for crit in [-11.0, -4.4, -2.2]:
        for t2m in [crit - 1.0, crit - 3.0]:
            prev_risk_idx = -1
            for hours in [0, 1, 2, 3, 5, 10]:
                risk = classify_risk(t2m, hours, crit, 2.0, 2)
                risk_idx = RISK_LEVELS.index(risk)
                assert risk_idx >= prev_risk_idx, (
                    f"More hours ({hours}) lowered risk: "
                    f"{RISK_LEVELS[prev_risk_idx]} → {risk}"
                )
                prev_risk_idx = risk_idx


# ------------------------------------------------------------------
# Snow rule
# ------------------------------------------------------------------

def test_snow_only_lowers_risk():
    """Snow rule must never increase the risk class."""
    for base_risk in RISK_LEVELS:
        for depth in [0.0, 3.0, 5.0, 10.0, 20.0]:
            result = apply_snow_rule(base_risk, depth, 5.0)
            assert RISK_LEVELS.index(result) <= RISK_LEVELS.index(base_risk), (
                f"Snow depth {depth} cm raised risk from {base_risk} to {result}"
            )


def test_snow_reduces_by_one_level():
    """With enough snow, risk drops exactly one level."""
    assert apply_snow_rule("high", 10.0, 5.0) == "moderate"
    assert apply_snow_rule("moderate", 10.0, 5.0) == "low"
    assert apply_snow_rule("low", 10.0, 5.0) == "none_no_exceedance"
    assert apply_snow_rule("none_no_exceedance", 10.0, 5.0) == "none_no_exceedance"
    assert apply_snow_rule("none_dormant", 10.0, 5.0) == "none_dormant"


def test_snow_below_threshold_no_change():
    """Snow below threshold does not change risk."""
    assert apply_snow_rule("high", 3.0, 5.0) == "high"
    assert apply_snow_rule("moderate", 0.0, 5.0) == "moderate"


def test_snow_nan_no_change():
    """NaN snow depth does not change risk."""
    assert apply_snow_rule("high", np.nan, 5.0) == "high"


# ------------------------------------------------------------------
# Night grouping
# ------------------------------------------------------------------

def test_night_crosses_midnight():
    """A frost event from 22:00 to 03:00 local is one night."""
    utc_22_local = pd.Timestamp("2025-04-10 19:00")
    nid1, lh1 = assign_night_id(utc_22_local, utc_offset=3, night_start=18)
    assert nid1 == "2025-04-10"
    assert lh1 == 22

    utc_03_local = pd.Timestamp("2025-04-11 00:00")
    nid2, lh2 = assign_night_id(utc_03_local, utc_offset=3, night_start=18)
    assert nid2 == "2025-04-10", "03:00 local should belong to previous night"
    assert lh2 == 3


def test_daytime_excluded():
    """Hours during daytime (09:00–18:00 local) return None."""
    utc_noon = pd.Timestamp("2025-04-10 09:00")
    nid, lh = assign_night_id(utc_noon, utc_offset=3, night_start=18)
    assert nid is None


def test_night_start_included():
    """18:00 local is the start of the night window."""
    utc_18_local = pd.Timestamp("2025-04-10 15:00")
    nid, lh = assign_night_id(utc_18_local, utc_offset=3, night_start=18)
    assert nid == "2025-04-10"
    assert lh == 18


def test_0859_local_in_night():
    """08:59 local (rounded to 08:00 hour) is still in the night window."""
    utc_08_local = pd.Timestamp("2025-04-11 05:00")
    nid, lh = assign_night_id(utc_08_local, utc_offset=3, night_start=18)
    assert nid == "2025-04-10"
    assert lh == 8


# ------------------------------------------------------------------
# Stage → critical temp mapping
# ------------------------------------------------------------------

def test_every_stage_maps_to_c646():
    """Every model stage must map to the correct C-646 threshold."""
    expected = {
        "tillering": -11.0,     # C-646 tillering: 12°F
        "jointing": -4.4,       # C-646 jointing: 24°F
        "booting": -2.2,        # C-646 boot: 28°F
        "heading": -1.1,        # C-646 heading: 30°F
        "flowering": -1.1,      # C-646 flowering: 30°F
    }
    for stage, expected_temp in expected.items():
        actual = get_stage_critical_temp(stage, STAGE_TO_C646, C646_THRESHOLDS)
        assert actual == expected_temp, (
            f"Stage {stage}: expected {expected_temp}°C, got {actual}°C"
        )


def test_end_of_season_no_risk():
    """end_of_season (mature crop) has no critical temperature."""
    crit = get_stage_critical_temp("end_of_season", STAGE_TO_C646, C646_THRESHOLDS)
    assert np.isnan(crit)


def test_c646_keys_match_config():
    """C-646 key names must be exact: tillering, jointing, boot, heading, flowering."""
    expected_keys = {"tillering", "jointing", "boot", "heading", "flowering"}
    assert set(C646_THRESHOLDS.keys()) == expected_keys


def test_c646_matches_config_yaml():
    """Config.yaml frost_sensitivity wheat keys must match C-646 exactly."""
    from src.config.settings import load_config
    cfg = load_config()
    wheat = cfg["growth_stage"]["frost_sensitivity"]["wheat"]
    numeric = {k: v for k, v in wheat.items() if isinstance(v, (int, float))}
    assert numeric == C646_THRESHOLDS, (
        f"Config keys {set(numeric.keys())} != C-646 keys {set(C646_THRESHOLDS.keys())}"
    )


# ------------------------------------------------------------------
# Winter dormant
# ------------------------------------------------------------------

def test_dormant_before_greenup():
    """Before green-up - 10 days, cell-nights should be labelled dormant
    with risk = none for B and C baselines."""
    assert classify_risk(-25.0, 0, np.nan, 2.0, 2) == "none_no_exceedance"


def test_none_split():
    """RISK_LEVELS must have both none_dormant and none_no_exceedance."""
    assert "none_dormant" in RISK_LEVELS
    assert "none_no_exceedance" in RISK_LEVELS
    assert RISK_LEVELS.index("none_dormant") < RISK_LEVELS.index("low")
    assert RISK_LEVELS.index("none_no_exceedance") < RISK_LEVELS.index("low")


# ------------------------------------------------------------------
# Baseline ordering
# ------------------------------------------------------------------

def test_baseline_a_most_alarmist():
    """Baseline A (t2m < 0) is always at least as severe as B (stage-aware).

    For tillering (crit -11°C): if t2m = -5°C,
    A sees 5°C exceedance below 0, B sees nothing (above -11).
    """
    risk_a = classify_baseline_a(-5.0, 3, 2.0, 2)
    risk_b = classify_risk(-5.0, 0, -11.0, 2.0, 2)
    assert RISK_LEVELS.index(risk_a) >= RISK_LEVELS.index(risk_b)


# ------------------------------------------------------------------
# Reason string
# ------------------------------------------------------------------

def test_reason_contains_key_info():
    """Reason string must contain temperature, stage, and risk class."""
    reason = build_reason(-18.1, 6, -11.0, "tillering", 14.0, 5.0,
                          "high", "moderate")
    assert "-18.1" in reason
    assert "tillering" in reason
    assert "-11.0" in reason
    assert "moderate" in reason
    assert "snow" in reason.lower()
