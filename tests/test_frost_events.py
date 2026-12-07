"""Tests for Phase 5: frost-event detection on synthetic 1-D series."""
import numpy as np
import pandas as pd
import pytest

from src.features.frost_events import (
    compute_event_metrics,
    detect_frost_runs,
    merge_runs,
)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _make_times(n, start="2025-04-10T20:00:00", utc_offset_h=3):
    """UTC and local timestamp arrays for *n* hourly steps."""
    utc = pd.date_range(start, periods=n, freq="h").values
    local = utc + np.timedelta64(utc_offset_h, "h")
    return utc, local


def _metrics(t2m_c, start, end, times_utc, times_local,
             skt_c=None, snow_d=None, snow_c=None,
             levels=None, night_start=18, night_end=6):
    if skt_c is None:
        skt_c = t2m_c.copy()
    if levels is None:
        levels = [0, -2, -4, -6, -8]
    return compute_event_metrics(
        t2m_c, skt_c, snow_d, snow_c,
        times_utc, times_local,
        start, end, levels, night_start, night_end,
    )


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

def test_simple_event():
    """Single frost run: [1, 1, -2, -4, -1, 1, 1] → 1 event."""
    vals = np.array([1.0, 1.0, -2.0, -4.0, -1.0, 1.0, 1.0])
    runs = detect_frost_runs(vals, 0.0)
    assert runs == [(2, 5)]
    merged = merge_runs(runs, max_gap=2)
    assert merged == [(2, 5)]

    utc, local = _make_times(len(vals))
    m = _metrics(vals, 2, 5, utc, local)
    assert m["duration_h"] == 3
    assert m["frost_hours"] == 3
    assert m["min_t2m_c"] == -4.0
    assert m["degree_hours_below_0"] == 7.0  # 2 + 4 + 1


def test_merge_short_gap():
    """Two runs with 1-hour gap, max_gap=2 → merge into 1 event."""
    vals = np.array([-1.0, -2.0, 1.0, -3.0, -1.0])
    runs = detect_frost_runs(vals, 0.0)
    assert len(runs) == 2
    merged = merge_runs(runs, max_gap=2)
    assert len(merged) == 1
    assert merged[0] == (0, 5)

    utc, local = _make_times(len(vals))
    m = _metrics(vals, 0, 5, utc, local)
    assert m["duration_h"] == 5
    assert m["frost_hours"] == 4  # hour index 2 (val=1.0) is not frost
    assert m["min_t2m_c"] == -3.0


def test_keep_long_gap():
    """Two runs with 3-hour gap, max_gap=2 → stay as 2 events."""
    vals = np.array([-1.0, -2.0, 1.0, 1.0, 1.0, -3.0, -1.0])
    runs = detect_frost_runs(vals, 0.0)
    assert len(runs) == 2
    merged = merge_runs(runs, max_gap=2)
    assert len(merged) == 2
    assert merged[0] == (0, 2)
    assert merged[1] == (5, 7)


def test_midnight_crossing():
    """Frost from 22:00 to 04:00 local → mostly_night=True.

    Start UTC 19:00 (= 22:00 local), 7 frost hours spanning midnight.
    """
    vals = np.array([1.0, 1.0, -1.0, -2.0, -3.0, -2.0, -1.0, -0.5, -0.1, 1.0, 1.0])
    # start at 17:00 UTC so frost (idx 2 = 19:00 UTC = 22:00 local)
    utc, local = _make_times(len(vals), start="2025-04-10T17:00:00")
    runs = detect_frost_runs(vals, 0.0)
    merged = merge_runs(runs, max_gap=2)
    assert len(merged) == 1

    m = _metrics(vals, merged[0][0], merged[0][1], utc, local)
    assert m["mostly_night"] is True
    assert m["frost_hours"] == 7


def test_event_at_end_of_data():
    """Frost still below 0 at end of series → recovery_hours=NaN."""
    vals = np.array([1.0, 1.0, -2.0, -3.0])
    utc, local = _make_times(len(vals))
    runs = detect_frost_runs(vals, 0.0)
    assert runs == [(2, 4)]
    m = _metrics(vals, 2, 4, utc, local)
    assert m["frost_hours"] == 2
    assert m["min_t2m_c"] == -3.0
    assert np.isnan(m["recovery_hours"])


def test_no_frost():
    """All values >= 0 → no events."""
    vals = np.array([1.0, 2.0, 3.0, 0.5, 0.1])
    runs = detect_frost_runs(vals, 0.0)
    assert runs == []
    merged = merge_runs(runs, max_gap=2)
    assert merged == []
