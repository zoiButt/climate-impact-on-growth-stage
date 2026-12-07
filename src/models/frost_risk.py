"""Phase 9: explainable frost risk score per cell-night.

Combines frost hazard (Phase 5), cereal presence (Phase 6), growth stage
with ±10 day uncertainty (Phase 7), and snow depth/cover to produce an
explainable, per-cell-night frost risk classification.

Unit of analysis: grid cell × frost NIGHT (18:00–09:00 local time).
\
Three baselines:
  A = temperature only (t2m < 0 °C, any cereal cell)
  B = temperature + growth stage (t2m < stage critical temp, no snow)
  C = full model (stage-aware + snow insulation rule)

K-State C-646 thresholds are for SPRING freeze injury only. Before each
district's observed green-up date (minus 10 days for safety), nights are
labelled "winter dormant: outside spring-frost model" with risk = none.
Winterkill is out of scope.

Produces:
  data/processed/risk_cell_night.csv     — one row per (cell, night) with frost
  data/processed/risk_district_night.csv — district-level cereal area shares
  outputs/metrics/risk_baseline_comparison.txt
  outputs/metrics/risk_snow_sensitivity.txt
  outputs/figures/risk_map_april_coldest.png
  outputs/figures/risk_map_may_worst.png

Run:  python -m src.models.frost_risk [--overwrite]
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

# Ordered risk levels (index = severity)
# "none_dormant" = before spring green-up (winter dormancy, outside C-646 scope)
# "none_no_exceedance" = spring, but t2m did not drop below critical temp
RISK_LEVELS = ["none_dormant", "none_no_exceedance", "low", "moderate", "high"]


# ------------------------------------------------------------------
# Pure computation functions (no I/O, unit-testable)
# ------------------------------------------------------------------

def classify_risk(
    min_t2m_c: float,
    hours_below_crit: int,
    critical_temp_c: float,
    exceedance_moderate_deg: float,
    duration_threshold_hours: int,
) -> str:
    """Classify frost risk for a single cell-night.

    Parameters
    ----------
    min_t2m_c : minimum 2 m air temperature (°C) during the night
    hours_below_crit : hours where t2m < critical_temp_c
    critical_temp_c : K-State C-646 threshold for the growth stage (°C)
    exceedance_moderate_deg : degrees below critical for moderate/high split
    duration_threshold_hours : hours for the duration criterion (C-646 = 2)

    Returns
    -------
    One of "none_no_exceedance", "low", "moderate", "high"
    """
    if hours_below_crit <= 0 or np.isnan(min_t2m_c) or np.isnan(critical_temp_c):
        return "none_no_exceedance"

    exceedance = critical_temp_c - min_t2m_c  # positive = colder than threshold
    long = hours_below_crit >= duration_threshold_hours
    deep = exceedance > exceedance_moderate_deg

    if deep and long:
        return "high"
    elif deep or long:
        return "moderate"
    else:
        return "low"


def apply_snow_rule(risk: str, snow_depth_cm: float, threshold_cm: float) -> str:
    """Reduce risk by one level if snow depth >= threshold.

    Snow insulates the crown, so plant-level temperature is warmer than
    the 2 m air temperature measured by ERA5-Land.
    """
    if risk in ("none_dormant", "none_no_exceedance"):
        return risk
    if np.isnan(snow_depth_cm) or snow_depth_cm < threshold_cm:
        return risk
    idx = RISK_LEVELS.index(risk)
    # Drop one level but not below none_no_exceedance (index 1)
    return RISK_LEVELS[max(1, idx - 1)]


def classify_baseline_a(
    min_t2m_c: float,
    hours_below_zero: int,
    exceedance_moderate_deg: float,
    duration_threshold_hours: int,
) -> str:
    """Baseline A: temperature-only risk (threshold = 0 °C, no stage)."""
    return classify_risk(
        min_t2m_c, hours_below_zero, 0.0,
        exceedance_moderate_deg, duration_threshold_hours,
    )


def build_reason(
    min_t2m_c: float,
    hours_below_crit: int,
    critical_temp_c: float,
    stage: str,
    snow_depth_cm: float,
    snow_threshold_cm: float,
    risk_no_snow: str,
    risk_with_snow: str,
) -> str:
    """Plain-language explanation for a cell-night risk assessment."""
    parts = [f"{min_t2m_c:+.1f}°C"]

    if hours_below_crit > 0:
        parts.append(f"for {hours_below_crit}h below {critical_temp_c:.1f}°C")

    parts.append(f"({stage})")

    if not np.isnan(snow_depth_cm) and snow_depth_cm > 0:
        insulated = snow_depth_cm >= snow_threshold_cm
        note = "likely insulated" if insulated else "thin snow, limited insulation"
        parts.append(f"snow {snow_depth_cm:.0f}cm → {note}")

    if risk_with_snow != risk_no_snow:
        parts.append(f"risk: {risk_no_snow} → {risk_with_snow} (snow)")
    else:
        parts.append(f"risk: {risk_with_snow}")

    return "; ".join(parts)


def assign_night_id(utc_hour: pd.Timestamp, utc_offset: int, night_start: int) -> tuple:
    """Return (night_date, local_hour) for a UTC timestamp.

    A frost night runs from night_start (e.g. 18:00) local to night_end
    (e.g. 09:00) local next day.  The night is labelled by the LOCAL date
    at night_start.

    Returns
    -------
    (night_date_str, local_hour) or (None, None) if outside the night window.
    """
    local = utc_hour + pd.Timedelta(hours=utc_offset)
    local_hour = local.hour
    local_date = local.date()

    # Night window: night_start (18) to end of day, then 0 to night_end (9)
    # Hours 18-23 belong to that date's night
    # Hours 0-8 belong to the PREVIOUS date's night
    if local_hour >= night_start:
        return str(local_date), local_hour
    elif local_hour < 9:  # before night_end
        prev = local - pd.Timedelta(days=1)
        return str(prev.date()), local_hour
    else:
        return None, None


def get_stage_critical_temp(stage: str, stage_to_c646: dict, frost_sens: dict) -> float:
    """Look up K-State C-646 critical temperature for a growth stage.

    Returns NaN for end_of_season or unknown stages.
    """
    c646_key = stage_to_c646.get(stage)
    if c646_key is None:
        return np.nan
    return frost_sens.get(c646_key, np.nan)


# ------------------------------------------------------------------
# Night-grouping and cell-night computation
# ------------------------------------------------------------------

def build_cell_nights(
    ds: xr.Dataset,
    growth_df: pd.DataFrame,
    cereal_ds: xr.Dataset,
    phenology_df: pd.DataFrame | None,
    cfg: dict,
    season: int = 2025,
) -> pd.DataFrame:
    """Build the cell × night dataframe from hourly ERA5 data.

    Only includes cells with cereal_fraction > 0 and nights with t2m < 0.
    If *phenology_df* is None (e.g. backtest without S2), green-up dates
    are predicted from GDD thresholds (first date district-mean GDD >=
    jointing threshold).
    """
    rcfg = cfg["risk_score"]
    gcfg = cfg["growth_stage"]
    utc_offset = rcfg["utc_offset_hours"]
    night_start = rcfg["night_start_local"]
    night_end = rcfg["night_end_local"]
    exc_deg = rcfg["exceedance_moderate_deg"]
    dur_hrs = rcfg["duration_threshold_hours"]
    snow_thresh = rcfg["snow_insulation_depth_cm"]
    stage_to_c646 = rcfg["stage_to_c646"]
    frost_sens = {k: v for k, v in gcfg["frost_sensitivity"]["wheat"].items()
                  if isinstance(v, (int, float))}

    # Cereal fraction per cell
    cereal_frac = cereal_ds["cereal_fraction"].values  # (lat, lon)
    cereal_area = cereal_ds["cereal_area_km2"].values
    lats = cereal_ds["latitude"].values
    lons = cereal_ds["longitude"].values

    # Build green-up lookup: district → earliest spring date (green-up - 10d)
    greenup_lookup = {}
    if phenology_df is not None and not phenology_df.empty:
        for _, row in phenology_df.iterrows():
            gu = pd.Timestamp(row["greenup_date"])
            spring_start = gu - pd.Timedelta(days=10)
            greenup_lookup[row["district"]] = spring_start
        log.info("Spring start dates from S2 phenology (green-up - 10d): %s",
                 {d: str(v.date()) for d, v in sorted(greenup_lookup.items())})
    else:
        # Fallback: predict green-up from GDD — first date district-mean GDD >= jointing
        # Uses the jointing threshold from growth_stage thresholds
        jointing_gdd = None
        for stage in ["jointing"]:
            # Find jointing GDD from the growth_stage_daily.csv
            first_jointing = growth_df[growth_df["stage"] == stage]
            if not first_jointing.empty:
                jointing_gdd = first_jointing["gdd_cumulative"].min()
                break
        if jointing_gdd is None:
            jointing_gdd = 200  # safe fallback
            log.warning("Could not determine jointing GDD; using fallback %d", jointing_gdd)

        for district in growth_df["district"].unique():
            dist_df = growth_df[growth_df["district"] == district].sort_values("date_utc")
            dist_dates = dist_df.groupby("date_utc")["gdd_cumulative"].mean()
            reached = dist_dates[dist_dates >= jointing_gdd]
            if not reached.empty:
                gu = pd.Timestamp(reached.index[0])
                greenup_lookup[district] = gu - pd.Timedelta(days=10)
        log.info("Spring start dates from GDD-predicted green-up (jointing GDD %.0f - 10d): %s",
                 jointing_gdd,
                 {d: str(v.date()) for d, v in sorted(greenup_lookup.items())})

    # Build growth stage lookup: (lat, lon, date_utc) → (stage, stage_m10, stage_p10)
    stage_lookup = {}
    for _, row in growth_df.iterrows():
        key = (round(row["lat"], 2), round(row["lon"], 2), row["date_utc"])
        stage_lookup[key] = (row["stage"], row["stage_minus10d"], row["stage_plus10d"])

    # District lookup per cell
    # The district var in the interim ds is per cell; grab from growth_df
    cell_district = {}
    for _, row in growth_df.drop_duplicates(subset=["lat", "lon"]).iterrows():
        cell_district[(round(row["lat"], 2), round(row["lon"], 2))] = row["district"]

    # Extract hourly arrays
    times = pd.DatetimeIndex(ds["time"].values)
    t2m_c = ds["t2m_c"].values       # (time, lat, lon)
    skt_c = ds["skt_c"].values
    snow_d = ds["snow_depth_cm"].values
    snow_c = ds["snow_cover_pct"].values

    # Assign each hour to a night (or None)
    hour_nights = []
    for t in times:
        ts = pd.Timestamp(t)
        nid, lh = assign_night_id(ts, utc_offset, night_start)
        hour_nights.append((nid, lh))

    # Process cell by cell
    n_lat, n_lon = cereal_frac.shape
    rows = []
    n_dormant = 0
    n_processed = 0

    for i in range(n_lat):
        for j in range(n_lon):
            if cereal_frac[i, j] <= 0:
                continue

            lat_val = round(float(lats[i]), 2)
            lon_val = round(float(lons[j]), 2)
            district = cell_district.get((lat_val, lon_val), "Unknown")
            spring_start = greenup_lookup.get(district)

            # Group hours into nights
            night_hours: dict[str, list[int]] = {}
            for ti, (nid, _lh) in enumerate(hour_nights):
                if nid is not None:
                    night_hours.setdefault(nid, []).append(ti)

            for night_date, hour_indices in sorted(night_hours.items()):
                t2m_night = t2m_c[hour_indices, i, j]

                # Skip if no frost at all (t2m never < 0)
                if t2m_night.min() >= 0.0:
                    continue

                min_idx_local = int(np.argmin(t2m_night))
                min_ti = hour_indices[min_idx_local]
                min_t2m = float(t2m_night[min_idx_local])
                min_skt = float(skt_c[min_ti, i, j])
                snow_depth_at_min = float(snow_d[min_ti, i, j])
                snow_cover_at_min = float(snow_c[min_ti, i, j])

                # Hours below 0 (for baseline A)
                hours_below_zero = int((t2m_night < 0.0).sum())

                # Look up stage for the night date (UTC date = night_date for
                # hours before midnight, night_date+1 for hours after)
                # Use the night_date as the stage date
                stage_key = (lat_val, lon_val, night_date)
                stage_info = stage_lookup.get(stage_key)
                if stage_info is None:
                    # Try next day (night spans midnight)
                    next_date = str((pd.Timestamp(night_date) + pd.Timedelta(days=1)).date())
                    stage_info = stage_lookup.get((lat_val, lon_val, next_date))
                if stage_info is None:
                    continue

                stage, stage_m10, stage_p10 = stage_info

                # Check spring scope
                night_ts = pd.Timestamp(night_date)
                if spring_start is not None and night_ts < spring_start:
                    n_dormant += 1
                    rows.append({
                        "lat": lat_val,
                        "lon": lon_val,
                        "district": district,
                        "night_date": night_date,
                        "cereal_fraction": round(float(cereal_frac[i, j]), 4),
                        "cereal_area_km2": round(float(cereal_area[i, j]), 2),
                        "min_t2m_c": round(min_t2m, 2),
                        "min_skt_c": round(min_skt, 2),
                        "hours_below_zero": hours_below_zero,
                        "snow_depth_cm": round(snow_depth_at_min, 1),
                        "snow_cover_pct": round(snow_cover_at_min, 1),
                        "stage": stage,
                        "stage_minus10d": stage_m10,
                        "stage_plus10d": stage_p10,
                        "critical_temp_c": np.nan,
                        "critical_temp_best_c": np.nan,
                        "critical_temp_worst_c": np.nan,
                        "hours_below_crit": 0,
                        "hours_below_crit_best": 0,
                        "hours_below_crit_worst": 0,
                        "dormant": True,
                        "risk_A": classify_baseline_a(min_t2m, hours_below_zero, exc_deg, dur_hrs),
                        "risk_B": "none_dormant",
                        "risk_C": "none_dormant",
                        "risk_B_best": "none_dormant",
                        "risk_B_worst": "none_dormant",
                        "risk_C_best": "none_dormant",
                        "risk_C_worst": "none_dormant",
                        "reason": (
                            f"winter dormant: outside spring-frost model "
                            f"(green-up {spring_start.date()} - 10d); "
                            f"min t2m {min_t2m:+.1f}°C; winterkill out of scope"
                        ),
                    })
                    continue

                n_processed += 1

                # Critical temps for central / best / worst case stages
                crit = get_stage_critical_temp(stage, stage_to_c646, frost_sens)
                crit_best = get_stage_critical_temp(stage_m10, stage_to_c646, frost_sens)
                crit_worst = get_stage_critical_temp(stage_p10, stage_to_c646, frost_sens)

                # Hours below each critical temp
                h_crit = int((t2m_night < crit).sum()) if not np.isnan(crit) else 0
                h_crit_best = int((t2m_night < crit_best).sum()) if not np.isnan(crit_best) else 0
                h_crit_worst = int((t2m_night < crit_worst).sum()) if not np.isnan(crit_worst) else 0

                # Classify: Baseline B (stage, no snow)
                risk_B = classify_risk(min_t2m, h_crit, crit, exc_deg, dur_hrs)
                risk_B_best = classify_risk(min_t2m, h_crit_best, crit_best, exc_deg, dur_hrs)
                risk_B_worst = classify_risk(min_t2m, h_crit_worst, crit_worst, exc_deg, dur_hrs)

                # Classify: Baseline C (stage + snow)
                risk_C = apply_snow_rule(risk_B, snow_depth_at_min, snow_thresh)
                risk_C_best = apply_snow_rule(risk_B_best, snow_depth_at_min, snow_thresh)
                risk_C_worst = apply_snow_rule(risk_B_worst, snow_depth_at_min, snow_thresh)

                # Baseline A
                risk_A = classify_baseline_a(min_t2m, hours_below_zero, exc_deg, dur_hrs)

                # Reason (central estimate, with snow)
                reason = build_reason(
                    min_t2m, h_crit, crit, stage,
                    snow_depth_at_min, snow_thresh, risk_B, risk_C,
                )

                rows.append({
                    "lat": lat_val,
                    "lon": lon_val,
                    "district": district,
                    "night_date": night_date,
                    "cereal_fraction": round(float(cereal_frac[i, j]), 4),
                    "cereal_area_km2": round(float(cereal_area[i, j]), 2),
                    "min_t2m_c": round(min_t2m, 2),
                    "min_skt_c": round(min_skt, 2),
                    "hours_below_zero": hours_below_zero,
                    "snow_depth_cm": round(snow_depth_at_min, 1),
                    "snow_cover_pct": round(snow_cover_at_min, 1),
                    "stage": stage,
                    "stage_minus10d": stage_m10,
                    "stage_plus10d": stage_p10,
                    "critical_temp_c": round(crit, 1) if not np.isnan(crit) else None,
                    "critical_temp_best_c": round(crit_best, 1) if not np.isnan(crit_best) else None,
                    "critical_temp_worst_c": round(crit_worst, 1) if not np.isnan(crit_worst) else None,
                    "hours_below_crit": h_crit,
                    "hours_below_crit_best": h_crit_best,
                    "hours_below_crit_worst": h_crit_worst,
                    "dormant": False,
                    "risk_A": risk_A,
                    "risk_B": risk_B,
                    "risk_C": risk_C,
                    "risk_B_best": risk_B_best,
                    "risk_B_worst": risk_B_worst,
                    "risk_C_best": risk_C_best,
                    "risk_C_worst": risk_C_worst,
                    "reason": reason,
                })

    log.info("Cell-nights: %d spring, %d dormant, %d total",
             n_processed, n_dormant, len(rows))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# District aggregation
# ------------------------------------------------------------------

def aggregate_district_nights(cell_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cell-night risk to district × night.

    For each (district, night_date), compute the share of cereal area
    in each risk class for every baseline.
    """
    risk_cols = ["risk_A", "risk_B", "risk_C",
                 "risk_B_best", "risk_B_worst",
                 "risk_C_best", "risk_C_worst"]
    rows = []

    for (district, night_date), grp in cell_df.groupby(["district", "night_date"]):
        total_cereal = grp["cereal_area_km2"].sum()
        if total_cereal <= 0:
            continue

        row = {
            "district": district,
            "night_date": night_date,
            "cereal_area_km2": round(total_cereal, 2),
            "n_cells": len(grp),
            "min_t2m_c": round(grp["min_t2m_c"].min(), 2),
            "dominant_stage": grp.loc[~grp["dormant"], "stage"].mode().iloc[0]
                if (~grp["dormant"]).any() and not grp.loc[~grp["dormant"], "stage"].mode().empty
                else "dormant",
            "mean_snow_depth_cm": round(grp["snow_depth_cm"].mean(), 1),
            "n_dormant_cells": int(grp["dormant"].sum()),
        }

        for rc in risk_cols:
            for level in RISK_LEVELS:
                mask = grp[rc] == level
                area = grp.loc[mask, "cereal_area_km2"].sum()
                row[f"{rc}_{level}_km2"] = round(area, 2)
                row[f"{rc}_{level}_share"] = round(area / total_cereal, 4) if total_cereal > 0 else 0.0

        rows.append(row)

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Snow sensitivity analysis
# ------------------------------------------------------------------

def snow_sensitivity(cell_df: pd.DataFrame, depths: list[float], cfg: dict,
                     season: int = 2025) -> str:
    """Run snow rule at multiple depth thresholds and report April coldest night.

    A HIGHER depth threshold is MORE strict (fewer cells qualify as insulated),
    so more cereal area remains at high risk.  5 cm is the most generous
    setting; 20 cm is the most conservative.
    """
    # Find coldest April night (spring cells only)
    april = cell_df[
        (cell_df["night_date"] >= f"{season}-04-01") &
        (cell_df["night_date"] <= f"{season}-04-30") &
        (~cell_df["dormant"])
    ]
    if april.empty:
        return "No spring frost nights in April.\n"

    coldest_date = april.groupby("night_date")["min_t2m_c"].min().idxmin()
    coldest = april[april["night_date"] == coldest_date].copy()
    total_cereal = coldest["cereal_area_km2"].sum()

    lines = [
        "SNOW INSULATION SENSITIVITY — coldest April night: " + coldest_date,
        "",
        "A higher snow-depth threshold is MORE strict: fewer cells count as",
        "insulated, so MORE cereal area stays at high/moderate risk.",
        "5 cm is the most generous (most cells insulated);",
        "20 cm is the most conservative (fewest cells insulated).",
        "",
        "The April result depends strongly on this assumption.",
        "'Snow insulation threshold for Sivas wheat' is a funded-phase",
        "research question (field measurement of crown temperature vs.",
        "snow depth under continental-climate conditions).",
        "",
    ]

    # Province-wide table: B, then C at each depth
    risk_active = ["none_no_exceedance", "low", "moderate", "high"]
    header = f"  {'Model':<16}" + "".join(f"{lv:>14}" for lv in risk_active)
    lines.append("Province-wide cereal area shares (coldest April night):")
    lines.append(header)
    lines.append("  " + "-" * (16 + 14 * len(risk_active)))

    def _shares(risk_series):
        shares = {}
        for lv in risk_active:
            area = coldest.loc[risk_series == lv, "cereal_area_km2"].sum()
            shares[lv] = area / total_cereal * 100 if total_cereal > 0 else 0
        return shares

    # Baseline B
    b_shares = _shares(coldest["risk_B"])
    lines.append(f"  {'B (no snow)':<16}" +
                 "".join(f"{b_shares[lv]:>13.1f}%" for lv in risk_active))

    # C at each depth
    for depth in depths:
        risk_col = coldest["risk_B"].apply(
            lambda r, d=depth: apply_snow_rule(r, coldest.loc[r.name, "snow_depth_cm"], d)
            if hasattr(r, 'name') else r
        )
        # Recompute properly using index
        risk_vals = []
        for idx, row in coldest.iterrows():
            risk_vals.append(apply_snow_rule(row["risk_B"], row["snow_depth_cm"], depth))
        risk_series = pd.Series(risk_vals, index=coldest.index)
        c_shares = _shares(risk_series)
        lines.append(f"  {'C @' + str(int(depth)) + 'cm':<16}" +
                     "".join(f"{c_shares[lv]:>13.1f}%" for lv in risk_active))

    lines.append("")

    # Per-district detail
    lines.append("Per-district high-risk share (coldest April night):")
    hdr2 = f"  {'District':<14} {'B':>8}" + "".join(f"  C@{int(d)}cm" for d in depths)
    lines.append(hdr2)
    lines.append("  " + "-" * (14 + 8 + 8 * len(depths)))

    for district in sorted(coldest["district"].unique()):
        dgrp = coldest[coldest["district"] == district]
        dtotal = dgrp["cereal_area_km2"].sum()
        if dtotal <= 0:
            continue

        b_high = dgrp.loc[dgrp["risk_B"] == "high", "cereal_area_km2"].sum() / dtotal * 100
        depth_pcts = []
        for depth in depths:
            risk_at_d = dgrp.apply(
                lambda r, d=depth: apply_snow_rule(r["risk_B"], r["snow_depth_cm"], d),
                axis=1,
            )
            c_high = dgrp.loc[risk_at_d == "high", "cereal_area_km2"].sum() / dtotal * 100
            depth_pcts.append(c_high)

        line = f"  {district:<14} {b_high:>7.0f}%"
        line += "".join(f"  {p:>5.0f}%" for p in depth_pcts)
        lines.append(line)

    lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------
# Baseline comparison
# ------------------------------------------------------------------

def _default_risk_periods(season: int) -> list[tuple[str, str, str]]:
    """Season-specific frost periods for baseline comparison."""
    if season == 2025:
        return [
            ("April 9\u201313 frost", "2025-04-09", "2025-04-13"),
            ("May 2025 frost nights", "2025-05-01", "2025-05-16"),
        ]
    elif season == 2016:
        return [
            ("April 15\u201325 broad window", "2016-04-15", "2016-04-25"),
            ("April 20\u201322 frost", "2016-04-20", "2016-04-22"),
        ]
    else:
        return [
            (f"April {season}", f"{season}-04-01", f"{season}-04-30"),
        ]


def baseline_comparison(cell_df: pd.DataFrame, district_df: pd.DataFrame,
                        cfg: dict, season: int = 2025,
                        frost_periods: list[tuple[str, str, str]] | None = None) -> str:
    """Compute A/B/C comparison for key periods and describe results."""
    risk_active = ["none_dormant", "none_no_exceedance", "low", "moderate", "high"]

    lines = [
        "=" * 72,
        f"FROST RISK BASELINE COMPARISON — season {season}",
        "=" * 72,
        "",
        "Baselines:",
        "  A = temperature only (t2m < 0\u00b0C, any cereal cell)",
        "  B = temperature + growth stage (K-State C-646, no snow)",
        "  C = full model (stage + snow insulation)",
        "",
        "Risk classes: none_dormant (before green-up, C-646 not applicable),",
        "  none_no_exceedance (spring, t2m above stage threshold),",
        "  low, moderate, high.",
        "",
        "K-State C-646 thresholds are plant-level temperatures for 2-hour",
        "exposure. ERA5-Land 2 m air temperature overstates frost exposure,",
        "especially under snow cover.",
        "",
        "IMPORTANT: The April result depends strongly on the snow insulation",
        "assumption (5 cm depth threshold, marked ASSUMPTION). See the snow",
        "sensitivity analysis for how results change at 5, 10, and 20 cm.",
        "'Snow insulation threshold for Sivas wheat' is a funded-phase",
        "research question.",
        "",
    ]

    periods = frost_periods if frost_periods else _default_risk_periods(season)

    # Short column labels for display
    col_short = {"none_dormant": "dormant", "none_no_exceedance": "no_exc",
                 "low": "low", "moderate": "moderate", "high": "high"}

    for period_name, start, end in periods:
        lines.append("-" * 72)
        lines.append(f"Period: {period_name} ({start} to {end})")
        lines.append("-" * 72)

        period_all = cell_df[
            (cell_df["night_date"] >= start) &
            (cell_df["night_date"] <= end)
        ]
        period_spring = period_all[~period_all["dormant"]]

        if period_all.empty:
            lines.append("  No frost cell-nights in this period.")
            lines.append("")
            continue

        total_cereal = period_all["cereal_area_km2"].sum()
        n_nights = period_all["night_date"].nunique()
        n_dormant = period_all["dormant"].sum()
        lines.append(f"  Cell-nights: {len(period_all)} ({n_dormant} dormant, "
                     f"{len(period_spring)} spring)")
        lines.append(f"  Frost nights: {n_nights}")
        if not period_spring.empty:
            lines.append(f"  Min t2m (spring cells): {period_spring['min_t2m_c'].min():.1f}°C")
            lines.append(f"  Mean snow depth: {period_spring['snow_depth_cm'].mean():.1f} cm")
        lines.append("")

        # Province-wide shares per baseline
        hdr = f"  {'Baseline':<12}" + "".join(f"{col_short[lv]:>10}" for lv in risk_active)
        lines.append(hdr)
        for baseline in ["risk_A", "risk_B", "risk_C",
                         "risk_B_best", "risk_B_worst",
                         "risk_C_best", "risk_C_worst"]:
            shares = []
            for level in risk_active:
                area = period_all.loc[period_all[baseline] == level, "cereal_area_km2"].sum()
                shares.append(area / total_cereal * 100 if total_cereal > 0 else 0)
            label = baseline.replace("risk_", "")
            lines.append(f"  {label:<12}" + "".join(f"{s:>9.1f}%" for s in shares))
        lines.append("")

    # --- Per-district detail for each period's coldest night ---
    for period_name, start, end in periods:
        period_spring = cell_df[
            (cell_df["night_date"] >= start) &
            (cell_df["night_date"] <= end) &
            (~cell_df["dormant"])
        ]
        if period_spring.empty:
            continue

        lines.append("-" * 72)
        lines.append(f"Per-district detail: {period_name} (best / central / worst case)")
        lines.append("-" * 72)

        for dist in sorted(period_spring["district"].unique()):
            dgrp = period_spring[period_spring["district"] == dist]
            if dgrp.empty:
                continue
            min_t = dgrp["min_t2m_c"].min()
            n_nights_d = dgrp["night_date"].nunique()
            stages_central = dgrp["stage"].unique()
            stages_best = dgrp["stage_minus10d"].unique()
            stages_worst = dgrp["stage_plus10d"].unique()

            lines.append(f"  {dist}: {n_nights_d} frost nights, min t2m {min_t:.1f}\u00b0C")
            lines.append(f"    Stages \u2014 best: {', '.join(stages_best)}, "
                         f"central: {', '.join(stages_central)}, "
                         f"worst: {', '.join(stages_worst)}")

            dtotal = dgrp["cereal_area_km2"].sum()
            if dtotal > 0:
                for case_name, risk_col in [("best", "risk_C_best"),
                                             ("central", "risk_C"),
                                             ("worst", "risk_C_worst")]:
                    high_pct = dgrp.loc[dgrp[risk_col] == "high", "cereal_area_km2"].sum() / dtotal * 100
                    mod_pct = dgrp.loc[dgrp[risk_col] == "moderate", "cereal_area_km2"].sum() / dtotal * 100
                    low_pct = dgrp.loc[dgrp[risk_col] == "low", "cereal_area_km2"].sum() / dtotal * 100
                    lines.append(f"    C ({case_name}): high {high_pct:.0f}%, "
                                 f"moderate {mod_pct:.0f}%, low {low_pct:.0f}%")
        lines.append("")

    # Şarkışla focus (2025 only — 20-40% yield loss reported)
    if season == 2025:
        lines.append("-" * 72)
        lines.append("\u015eark\u0131\u015fla district (20\u201340% yield loss reported July 2025, mixed causes)")
        lines.append("-" * 72)
        sark = cell_df[cell_df["district"] == "\u015eark\u0131\u015fla"]
        sark_spring = sark[~sark["dormant"]]

        if sark_spring.empty:
            lines.append("  No spring frost cell-nights for \u015eark\u0131\u015fla.")
        else:
            lines.append(f"  Spring frost cell-nights: {len(sark_spring)}")
            lines.append(f"  Min t2m: {sark_spring['min_t2m_c'].min():.1f}\u00b0C")
            lines.append(f"  Frost nights: {sark_spring['night_date'].nunique()}")
            total = sark_spring["cereal_area_km2"].sum()
            lines.append("")
            hdr = f"  {'Baseline':<12}" + "".join(f"{col_short[lv]:>10}" for lv in risk_active)
            lines.append(hdr)
            for baseline in ["risk_A", "risk_B", "risk_C"]:
                shares = []
                for level in risk_active:
                    area = sark_spring.loc[sark_spring[baseline] == level, "cereal_area_km2"].sum()
                    shares.append(area / total * 100 if total > 0 else 0)
                label = baseline.replace("risk_", "")
                lines.append(f"  {label:<12}" + "".join(f"{s:>9.1f}%" for s in shares))

            lines.append("")
            lines.append("  Note: July Ministry report attributes 20\u201340% yield loss in \u015eark\u0131\u015fla")
            lines.append("  to cold earlier months AND lack of spring rain. This is a mixed-cause")
            lines.append("  signal (frost + drought), not a pure frost label. The risk score")
            lines.append("  captures frost exposure only; drought is not modeled.")

    lines.append("")
    lines.append("=" * 72)
    lines.append("INTERPRETATION NOTES")
    lines.append("=" * 72)

    # Compute actual summaries for each period
    for period_name, start, end in periods:
        period_cells = cell_df[
            (cell_df["night_date"] >= start) &
            (cell_df["night_date"] <= end) &
            (~cell_df["dormant"])
        ]
        if period_cells.empty:
            continue
        p_total = period_cells["cereal_area_km2"].sum()
        p_a_high = period_cells.loc[period_cells["risk_A"] == "high", "cereal_area_km2"].sum() / p_total * 100
        p_b_high = period_cells.loc[period_cells["risk_B"] == "high", "cereal_area_km2"].sum() / p_total * 100
        p_c_high = period_cells.loc[period_cells["risk_C"] == "high", "cereal_area_km2"].sum() / p_total * 100
        p_c_mod = period_cells.loc[period_cells["risk_C"] == "moderate", "cereal_area_km2"].sum() / p_total * 100
        p_snow = period_cells["snow_depth_cm"].mean()

        lines.append("")
        lines.append(f"{period_name}:")
        lines.append(f"  Baseline A: {p_a_high:.0f}% high risk.")
        lines.append(f"  Baseline B: {p_b_high:.0f}% high risk.")
        lines.append(f"  Baseline C: {p_c_high:.0f}% high, {p_c_mod:.0f}% moderate.")
        lines.append(f"  Mean snow depth: {p_snow:.1f} cm.")
        if p_c_high < p_b_high:
            lines.append(f"  Snow reduces high from {p_b_high:.0f}% to {p_c_high:.0f}%.")
        lines.append("  CAVEAT: this result depends strongly on the snow assumption.")

    lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------
# Maps
# ------------------------------------------------------------------

def make_risk_maps(cell_df: pd.DataFrame, cfg: dict, season: int = 2025) -> None:
    """Generate risk maps for coldest April night and worst May night."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import matplotlib.patches as mpatches

    sc = season_config(season)
    fig_dir = project_path(sc["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    risk_cmap = ListedColormap([
        "#bdc3c7",   # none_dormant (grey)
        "#2ecc71",   # none_no_exceedance (green)
        "#f1c40f",   # low (yellow)
        "#e67e22",   # moderate (orange)
        "#e74c3c",   # high (red)
    ])
    risk_order = {level: i for i, level in enumerate(RISK_LEVELS)}

    # Load district boundaries for overlay
    try:
        import geopandas as gpd
        boundaries_path = project_path("data/external/sivas_districts.gpkg")
        if boundaries_path.exists():
            districts_gdf = gpd.read_file(boundaries_path)
        else:
            districts_gdf = None
    except Exception:
        districts_gdf = None

    for period_name, start, end, filename in [
        ("Coldest April night", f"{season}-04-01", f"{season}-04-30", "risk_map_april_coldest.png"),
        ("Worst May night", f"{season}-05-01", f"{season}-05-31", "risk_map_may_worst.png"),
    ]:
        period = cell_df[
            (cell_df["night_date"] >= start) &
            (cell_df["night_date"] <= end) &
            (~cell_df["dormant"])
        ]
        if period.empty:
            log.warning("No spring frost nights for %s", period_name)
            continue

        # Find the night with the lowest min t2m
        coldest_night = period.groupby("night_date")["min_t2m_c"].min().idxmin()
        night_data = period[period["night_date"] == coldest_night].copy()

        # Map risk_C to numeric for coloring
        night_data["risk_num"] = night_data["risk_C"].map(risk_order)

        fig, ax = plt.subplots(1, 1, figsize=(10, 8))

        if districts_gdf is not None:
            districts_gdf.boundary.plot(ax=ax, color="black", linewidth=0.8)

        sc = ax.scatter(
            night_data["lon"], night_data["lat"],
            c=night_data["risk_num"],
            cmap=risk_cmap, vmin=0, vmax=4,
            s=30, edgecolors="gray", linewidths=0.3,
            marker="s",
        )

        legend_labels = {
            "none_dormant": "Dormant",
            "none_no_exceedance": "No exceedance",
            "low": "Low",
            "moderate": "Moderate",
            "high": "High",
        }
        patches = [mpatches.Patch(color=risk_cmap(i), label=legend_labels[level])
                   for i, level in enumerate(RISK_LEVELS)]
        ax.legend(handles=patches, loc="lower right", title="Frost Risk (C)")

        min_t = night_data["min_t2m_c"].min()
        ax.set_title(f"{period_name}: {coldest_night} (min t2m = {min_t:.1f}°C)\n"
                     f"Cereal cells only — Baseline C (stage + snow)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        out_path = fig_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info("Saved %s", out_path)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(overwrite: bool = False, season: int = 2025) -> None:
    """Run Phase 9: frost risk score computation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    cfg = load_config()
    rcfg = cfg["risk_score"]
    sc = season_config(season)
    proc_dir = project_path(sc["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = project_path(sc["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Check output
    out_cell = proc_dir / "risk_cell_night.csv"
    out_dist = proc_dir / "risk_district_night.csv"
    if out_cell.exists() and out_dist.exists() and not overwrite:
        log.info("Outputs exist; use --overwrite to recompute. Skipping.")
        return

    # Load inputs
    log.info("Loading hourly ERA5 data …")
    ds = xr.open_dataset(project_path(sc["interim_file"]))

    log.info("Loading growth stage daily …")
    growth_df = pd.read_csv(proc_dir / "growth_stage_daily.csv")

    log.info("Loading cereal mask …")
    # Cereal mask is year-independent (WorldCereal 2021)
    cereal_ds = xr.open_dataset(project_path(rcfg["input_cereal_cells"]))

    # Phenology: load if available, None otherwise (backtest fallback)
    phenology_path = project_path(rcfg["input_phenology"])
    phenology_df = None
    if season == 2025 and phenology_path.exists():
        log.info("Loading phenology …")
        phenology_df = pd.read_csv(phenology_path)
    else:
        log.info("No S2 phenology for season %d; using GDD-predicted green-up.", season)

    # Build cell-night dataframe
    log.info("Building cell × night dataframe …")
    cell_df = build_cell_nights(ds, growth_df, cereal_ds, phenology_df, cfg, season=season)
    log.info("Cell-night rows: %d", len(cell_df))

    # Save cell-night
    cell_df.to_csv(out_cell, index=False)
    log.info("Saved %s", out_cell)

    # District aggregation
    log.info("Aggregating to district × night …")
    dist_df = aggregate_district_nights(cell_df)
    dist_df.to_csv(out_dist, index=False)
    log.info("Saved %s (%d rows)", out_dist, len(dist_df))

    # Baseline comparison
    log.info("Computing baseline comparison …")
    comparison = baseline_comparison(cell_df, dist_df, cfg, season=season)
    comp_path = metrics_dir / "risk_baseline_comparison.txt"
    comp_path.write_text(comparison)
    log.info("Saved %s", comp_path)
    print(comparison)

    # Snow sensitivity
    log.info("Running snow sensitivity analysis …")
    depths = rcfg["snow_sensitivity_depths_cm"]
    snow_text = snow_sensitivity(cell_df, depths, cfg, season=season)
    snow_path = metrics_dir / "risk_snow_sensitivity.txt"
    snow_path.write_text(snow_text)
    log.info("Saved %s", snow_path)
    print(snow_text)

    # Maps
    log.info("Generating risk maps …")
    make_risk_maps(cell_df, cfg, season=season)

    log.info("Phase 9 complete (season %d).", season)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Phase 9: frost risk score")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--season", type=int, default=2025, help="Spring year (default 2025)")
    args = p.parse_args()
    run(overwrite=args.overwrite, season=args.season)