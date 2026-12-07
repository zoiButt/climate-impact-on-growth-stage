"""Fetch and process station night minima for the bias-correction model.

For each configured station, fetches Mar–May hourly data from meteostat,
converts to local time (Europe/Istanbul, handling DST correctly), assigns
frost-night windows (18:00–09:00 local), filters nights with insufficient
station coverage, and computes per-night minimum temperature.

Run:  python -m src.correction.station_data [--project <GCP_ID>]
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from meteostat import hourly as meteostat_hourly

from src.acquisition.manifest import record as manifest_record
from src.config.settings import load_config, project_path

log = logging.getLogger(__name__)

# Turkey time zone history:
#   - Until 2016-09-07: standard UTC+2 (EET), summer UTC+3 (EEST)
#   - From 2016-09-08: permanent UTC+3 (TRT)
# Using Europe/Istanbul handles both eras correctly.
TZ_LOCAL = "Europe/Istanbul"


def _night_hours_in_window(start_local: int, end_local: int) -> int:
    """Expected hours in a night window (e.g. 18:00–09:00 = 15 hours)."""
    if end_local <= start_local:
        return (24 - start_local) + end_local
    return end_local - start_local


def assign_night_date(hour_local: pd.Timestamp, start_local: int,
                      end_local: int) -> pd.Timestamp | None:
    """Assign an hourly observation to a night date.

    Night of April 10 = April 10 18:00 through April 11 08:59 local.
    Returns the date at the start of the night window (April 10 in this case),
    or None if the hour falls outside any night window.
    """
    h = hour_local.hour
    if start_local <= h <= 23:
        return hour_local.normalize()
    elif 0 <= h < end_local:
        return (hour_local - pd.Timedelta(days=1)).normalize()
    return None


def fetch_station_hourly(wmo_id: str, year: int,
                         months: list[int]) -> pd.DataFrame:
    """Fetch hourly data from meteostat for one station and spring season."""
    start = datetime(year, months[0], 1)
    # End: last day of last month
    if months[-1] == 12:
        end = datetime(year + 1, 1, 1) - pd.Timedelta(hours=1)
    else:
        end = datetime(year, months[-1] + 1, 1) - pd.Timedelta(hours=1)

    ts = meteostat_hourly(wmo_id, start=start, end=end)
    df = ts.fetch()
    if df.empty:
        log.warning("No data for WMO %s in %d months %s", wmo_id, year, months)
        return pd.DataFrame()
    log.info("Fetched %d hourly rows for WMO %s, %d (providers: %s)",
             len(df), wmo_id, year, ts.providers)
    return df


def compute_night_minima(
    hourly_df: pd.DataFrame,
    start_local: int = 18,
    end_local: int = 9,
    min_hours: int = 12,
) -> tuple[pd.DataFrame, int, int]:
    """Compute per-night minimum temperature from hourly station data.

    Parameters
    ----------
    hourly_df : DataFrame with DatetimeIndex (UTC) and 'temp' column
    start_local : night window start (local hour)
    end_local : night window end (local hour, next day)
    min_hours : minimum valid station hours required per night

    Returns
    -------
    (night_df, n_total_nights, n_dropped)
    """
    if hourly_df.empty or "temp" not in hourly_df.columns:
        return pd.DataFrame(), 0, 0

    df = hourly_df[["temp"]].copy()
    df.index = pd.to_datetime(df.index, utc=True)

    # Convert to local time
    df["time_local"] = df.index.tz_convert(TZ_LOCAL)
    df["night_date"] = df["time_local"].apply(
        lambda t: assign_night_date(t, start_local, end_local)
    )

    # Drop hours outside night window
    df = df.dropna(subset=["night_date", "temp"])
    if df.empty:
        return pd.DataFrame(), 0, 0

    expected_hours = _night_hours_in_window(start_local, end_local)

    grouped = df.groupby("night_date")
    n_total = grouped.ngroups

    records = []
    n_dropped = 0
    for night_dt, grp in grouped:
        n_hours = len(grp)
        if n_hours < min_hours:
            n_dropped += 1
            continue
        min_idx = grp["temp"].idxmin()
        min_row = grp.loc[min_idx]
        records.append({
            "night_date": night_dt.date(),
            "station_min_c": float(grp["temp"].min()),
            "station_min_hour_local": int(min_row["time_local"].hour),
            "n_station_hours": n_hours,
            "expected_hours": expected_hours,
        })

    result = pd.DataFrame(records)
    if not result.empty:
        result["night_date"] = pd.to_datetime(result["night_date"])
    return result, n_total, n_dropped


def run(overwrite: bool = False) -> dict[str, Path]:
    """Fetch and save station night minima for all configured stations/years."""
    cfg = load_config()
    ccfg = cfg["correction"]
    external_dir = project_path(cfg["paths"]["external"])
    night_cfg = ccfg["night_window"]
    start_local = night_cfg["start_local"]
    end_local = night_cfg["end_local"]
    min_hours = night_cfg["min_station_hours"]
    months = ccfg["spring_months"]

    all_years = sorted(set(ccfg["training_years"] + ccfg["holdout_years"]))
    outputs = {}

    for skey, scfg in ccfg["stations"].items():
        wmo = scfg["wmo"]
        station_name = scfg["name"]
        all_nights = []
        total_dropped = 0
        total_total = 0

        for year in all_years:
            hourly_df = fetch_station_hourly(wmo, year, months)
            if hourly_df.empty:
                continue
            night_df, n_total, n_dropped = compute_night_minima(
                hourly_df, start_local, end_local, min_hours
            )
            total_dropped += n_dropped
            total_total += n_total
            if not night_df.empty:
                night_df["year"] = year
                night_df["wmo"] = wmo
                all_nights.append(night_df)

        if not all_nights:
            log.warning("No night data for station %s (%s)", skey, wmo)
            continue

        combined = pd.concat(all_nights, ignore_index=True)
        out_path = external_dir / f"station_nights_{wmo}.csv"

        if out_path.exists() and not overwrite:
            log.info("Already exists: %s (use --overwrite)", out_path)
            outputs[skey] = out_path
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_path, index=False)
        manifest_record(
            out_path,
            source=f"meteostat hourly, WMO {wmo} ({station_name})",
            wmo_id=wmo,
            years=str(all_years),
            role=scfg["role"],
            n_nights=len(combined),
            n_dropped_insufficient_hours=total_dropped,
            min_hours_required=min_hours,
        )
        log.info("Saved %s: %d nights (%d dropped for <%d hours out of %d total)",
                 out_path, len(combined), total_dropped, min_hours, total_total)
        outputs[skey] = out_path

    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    result = run(overwrite=args.overwrite)
    for name, path in result.items():
        print(f"  {name}: {path}")
