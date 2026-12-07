"""Phase 5: frost-event detection per ERA5-Land grid cell (HAZARD only).

Detects consecutive hours with t2m_c < 0 as frost events, merges short warm
gaps, computes per-event metrics, and aggregates to cell-daily and
district-daily summaries.

Produces:
  data/processed/frost_events.csv    — one row per frost event
  data/processed/cell_daily.csv      — per cell per UTC date
  data/processed/district_daily.csv  — per district per UTC date

Run:  python -m src.features.frost_events [--overwrite]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.config.settings import load_config, project_path, season_config

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Pure computation functions (no I/O, unit-testable)
# ------------------------------------------------------------------

def detect_frost_runs(
    values: np.ndarray, threshold: float
) -> list[tuple[int, int]]:
    """Find contiguous runs where *values* < *threshold*.

    Returns list of (start, end) index pairs where end is **exclusive**.
    """
    below = values < threshold
    if not below.any():
        return []
    diff = np.diff(below.astype(np.int8))
    starts = list(np.where(diff == 1)[0] + 1)
    ends = list(np.where(diff == -1)[0] + 1)
    if below[0]:
        starts.insert(0, 0)
    if below[-1]:
        ends.append(len(values))
    return list(zip(starts, ends))


def merge_runs(
    runs: list[tuple[int, int]], max_gap: int
) -> list[tuple[int, int]]:
    """Merge adjacent frost runs separated by <= *max_gap* hours."""
    if not runs:
        return []
    merged = [runs[0]]
    for start, end in runs[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def compute_event_metrics(
    t2m_c: np.ndarray,
    skt_c: np.ndarray,
    snow_depth_cm: np.ndarray | None,
    snow_cover_pct: np.ndarray | None,
    times_utc: np.ndarray,
    times_local: np.ndarray,
    start: int,
    end: int,
    intensity_levels: list[float],
    night_start: int,
    night_end: int,
) -> dict:
    """Compute all metrics for a single frost event (start to end, exclusive).

    *t2m_c*, *skt_c*, *snow_depth_cm*, *snow_cover_pct* are full 1-D arrays
    for the cell; *start*/*end* index into them.
    """
    span_t = t2m_c[start:end]
    span_skt = skt_c[start:end]
    frost_mask = span_t < 0.0

    # Minimum t2m_c
    min_idx_local = int(np.argmin(span_t))
    min_idx_global = start + min_idx_local
    min_t2m = float(span_t[min_idx_local])

    # Night classification: local hour of each frost hour
    local_hours = pd.DatetimeIndex(times_local[start:end]).hour
    frost_local_hours = local_hours[frost_mask]
    if len(frost_local_hours) > 0:
        is_night = (frost_local_hours >= night_start) | (frost_local_hours < night_end)
        mostly_night = bool(is_night.sum() > len(frost_local_hours) / 2)
    else:
        mostly_night = False

    # Recovery: hours from min to first hour >= 0 after the min
    recovery = np.nan
    for i in range(min_idx_global, len(t2m_c)):
        if t2m_c[i] >= 0.0:
            recovery = float(i - min_idx_global)
            break

    rec = {
        "start_utc": str(times_utc[start]),
        "end_utc": str(times_utc[end - 1]),
        "start_local": str(times_local[start]),
        "end_local": str(times_local[end - 1]),
        "duration_h": end - start,
        "frost_hours": int(frost_mask.sum()),
        "min_t2m_c": round(min_t2m, 2),
        "min_t2m_c_utc": str(times_utc[min_idx_global]),
        "min_skt_c": round(float(np.min(span_skt)), 2),
        "degree_hours_below_0": round(float((-span_t[frost_mask]).sum()), 2),
        "mostly_night": mostly_night,
        "recovery_hours": recovery,
    }

    # Intensity level hours
    for lvl in intensity_levels:
        col = f"hours_below_{abs(int(lvl))}" if lvl <= 0 else f"hours_below_p{int(lvl)}"
        rec[col] = int((span_t < lvl).sum())

    # Snow at coldest hour
    if snow_depth_cm is not None:
        rec["snow_depth_cm_at_min"] = round(float(snow_depth_cm[min_idx_global]), 1)
    else:
        rec["snow_depth_cm_at_min"] = np.nan
    if snow_cover_pct is not None:
        rec["snow_cover_pct_at_min"] = round(float(snow_cover_pct[min_idx_global]), 1)
    else:
        rec["snow_cover_pct_at_min"] = np.nan

    return rec


# ------------------------------------------------------------------
# Aggregation helpers
# ------------------------------------------------------------------

def _cell_daily_rows(
    t2m_c: np.ndarray,
    times_utc: np.ndarray,
    lat: float,
    lon: float,
    district: str,
) -> list[dict]:
    """Per-UTC-date summary for one cell."""
    dates = pd.DatetimeIndex(times_utc).date
    unique_dates = sorted(set(dates))
    rows = []
    for d in unique_dates:
        mask = dates == d
        vals = t2m_c[mask]
        t_min = float(np.min(vals))
        t_min_idx = np.where(mask)[0][int(np.argmin(vals))]
        frost_mask = vals < 0.0
        rows.append({
            "lat": lat,
            "lon": lon,
            "district": district,
            "date_utc": str(d),
            "t2m_min_c": round(t_min, 2),
            "t2m_min_utc": str(times_utc[t_min_idx]),
            "frost_hours": int(frost_mask.sum()),
            "degree_hours": round(float((-vals[frost_mask]).sum()), 2),
        })
    return rows


def build_district_daily(cell_daily: pd.DataFrame, ds: xr.Dataset) -> pd.DataFrame:
    """Area-weighted district-daily aggregation from cell_daily DataFrame."""
    # Build overlap lookup: (lat, lon) -> overlap_fraction
    in_prov = ds["in_province"].values.astype(bool)
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    overlap = {}
    for i in range(len(lats)):
        for j in range(len(lons)):
            if in_prov[i, j]:
                overlap[(round(float(lats[i]), 4), round(float(lons[j]), 4))] = float(
                    ds["overlap_fraction"].values[i, j]
                )

    cell_daily = cell_daily.copy()
    cell_daily["_lat_r"] = cell_daily["lat"].round(4)
    cell_daily["_lon_r"] = cell_daily["lon"].round(4)
    cell_daily["overlap_fraction"] = cell_daily.apply(
        lambda r: overlap.get((r["_lat_r"], r["_lon_r"]), 0.0), axis=1
    )

    rows = []
    for (district, date_utc), grp in cell_daily.groupby(["district", "date_utc"]):
        w = grp["overlap_fraction"].values
        w_sum = w.sum()
        if w_sum == 0:
            w_norm = np.ones(len(w)) / len(w)
        else:
            w_norm = w / w_sum

        coldest_idx = grp["t2m_min_c"].idxmin()
        rows.append({
            "district": district,
            "date_utc": date_utc,
            "t2m_min_weighted": round(float((grp["t2m_min_c"].values * w_norm).sum()), 2),
            "t2m_min_coldest": round(float(grp["t2m_min_c"].min()), 2),
            "coldest_lat": float(grp.loc[coldest_idx, "lat"]),
            "coldest_lon": float(grp.loc[coldest_idx, "lon"]),
            "frost_hours_weighted": round(float((grp["frost_hours"].values * w_norm).sum()), 1),
            "degree_hours_weighted": round(float((grp["degree_hours"].values * w_norm).sum()), 2),
            "cells_with_frost": int((grp["frost_hours"] > 0).sum()),
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Orchestrator
# ------------------------------------------------------------------

def run(overwrite: bool = False, season: int = 2025) -> dict[str, Path]:
    cfg = load_config()
    fcfg = cfg["frost_detection"]
    sc = season_config(season)
    out_dir = project_path(sc["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    dest_events = out_dir / "frost_events.csv"
    dest_cell = out_dir / "cell_daily.csv"
    dest_district = out_dir / "district_daily.csv"

    if all(p.exists() for p in [dest_events, dest_cell, dest_district]) and not overwrite:
        log.info("Output files exist (use --overwrite to replace)")
        return {"events": dest_events, "cell_daily": dest_cell, "district_daily": dest_district}

    # Load data
    ds = xr.open_dataset(project_path(sc["interim_file"]))
    in_prov = ds["in_province"].values.astype(bool)
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    times_utc = ds["time"].values
    times_local = ds["time_local"].values
    district_arr = ds["district"].values

    t2m_c_all = ds["t2m_c"].values       # (time, lat, lon)
    skt_c_all = ds["skt_c"].values
    snow_depth = ds["snow_depth_cm"].values if "snow_depth_cm" in ds else None
    snow_cover = ds["snow_cover_pct"].values if "snow_cover_pct" in ds else None

    threshold = fcfg["frost_threshold"]
    max_gap = fcfg["merge_gap_hours"]
    intensity_levels = fcfg["intensity_levels"]
    night_start = fcfg["night_start_local"]
    night_end = fcfg["night_end_local"]

    # --- Frost events ---
    event_rows = []
    cell_daily_rows = []
    n_cells = 0

    for i in range(len(lats)):
        for j in range(len(lons)):
            if not in_prov[i, j]:
                continue
            n_cells += 1
            lat = float(lats[i])
            lon = float(lons[j])
            dist = str(district_arr[i, j])
            t2m_1d = t2m_c_all[:, i, j]
            skt_1d = skt_c_all[:, i, j]
            sd_1d = snow_depth[:, i, j] if snow_depth is not None else None
            sc_1d = snow_cover[:, i, j] if snow_cover is not None else None

            # Detect and merge frost runs
            runs = detect_frost_runs(t2m_1d, threshold)
            merged = merge_runs(runs, max_gap)

            for s, e in merged:
                rec = compute_event_metrics(
                    t2m_1d, skt_1d, sd_1d, sc_1d,
                    times_utc, times_local,
                    s, e, intensity_levels, night_start, night_end,
                )
                rec["lat"] = lat
                rec["lon"] = lon
                rec["district"] = dist
                event_rows.append(rec)

            # Cell daily
            cell_daily_rows.extend(_cell_daily_rows(t2m_1d, times_utc, lat, lon, dist))

    events_df = pd.DataFrame(event_rows)
    cell_daily_df = pd.DataFrame(cell_daily_rows)

    log.info("Detected %d frost events across %d province cells", len(events_df), n_cells)

    # --- District daily ---
    district_daily_df = build_district_daily(cell_daily_df, ds)
    ds.close()

    # --- Write ---
    events_df.to_csv(dest_events, index=False)
    cell_daily_df.to_csv(dest_cell, index=False)
    district_daily_df.to_csv(dest_district, index=False)
    log.info("Wrote %s (%d rows)", dest_events.name, len(events_df))
    log.info("Wrote %s (%d rows)", dest_cell.name, len(cell_daily_df))
    log.info("Wrote %s (%d rows)", dest_district.name, len(district_daily_df))

    # Summary
    if len(events_df) > 0:
        events_df["_month"] = pd.to_datetime(events_df["start_utc"]).dt.month
        month_counts = events_df.groupby("_month").size()
        log.info("Events per month:\n%s", month_counts.to_string())
        coldest = events_df.loc[events_df["min_t2m_c"].idxmin()]
        log.info("Coldest event: %.1f°C at (%.2f, %.2f) on %s",
                 coldest["min_t2m_c"], coldest["lat"], coldest["lon"], coldest["min_t2m_c_utc"])

    return {"events": dest_events, "cell_daily": dest_cell, "district_daily": dest_district}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--season", type=int, default=2025, help="Spring year (default 2025)")
    args = ap.parse_args()
    run(overwrite=args.overwrite, season=args.season)
