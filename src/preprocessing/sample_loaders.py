"""Loaders + quality checks for the two preliminary 2024 sample files.

These samples are for testing parsing and feature code only. They are a single point
(ERA5-Land) and a regional average (Sentinel-2), not province-wide pilot data.

Run:  python -m src.preprocessing.sample_loaders <era5_csv> <s2_csv>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ERA5_SAMPLE_COLUMNS = {
    "valid_time": "timestamp, assumed UTC (ERA5 convention; not stated in file)",
    "swvl1": "volumetric soil water layer 1, m3 m-3",
    "t2m_celsius": "2 m temperature, degC (already converted from K)",
    "d2m_celsius": "2 m dewpoint, degC",
    "skt_celsius": "skin temperature, degC",
    "stl1_celsius": "soil temperature level 1, degC",
    "wind_speed_10m_m_s": "10 m wind speed, m s-1 (u/v components not kept)",
    "precipitation_raw_m": "precipitation, m per hour (behaves as hourly totals, not daily accumulation)",
}


def load_era5_sample(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(ERA5_SAMPLE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"ERA5 sample missing columns: {sorted(missing)}")
    df["valid_time"] = pd.to_datetime(df["valid_time"], utc=True)
    return df.set_index("valid_time").sort_index()


def qc_era5_sample(df: pd.DataFrame, expected_start: str | None = None,
                   expected_end_exclusive: str | None = None) -> dict:
    """Return a dict of findings. Does not modify or fill anything."""
    idx = df.index
    start = pd.Timestamp(expected_start, tz="UTC") if expected_start else idx.min().floor("D")
    end = (pd.Timestamp(expected_end_exclusive, tz="UTC") if expected_end_exclusive
           else idx.max() + pd.Timedelta("1h"))
    full = pd.date_range(start, end, freq="h", inclusive="left")
    missing_hours = full.difference(idx)

    gaps = {}
    for col in df.columns:
        na = df[col].isna()
        if na.any():
            runs = (na != na.shift()).cumsum()[na]
            gaps[col] = [
                {"from": str(g.index.min()), "to": str(g.index.max()), "hours": int(len(g))}
                for _, g in runs.groupby(runs)
            ]

    precip = df["precipitation_raw_m"]
    daily = precip.groupby(precip.index.date)
    decreases = int(sum((g.diff().iloc[1:] < -1e-9).sum() for _, g in daily))

    t = df.get("t2m_celsius")
    return {
        "rows": int(len(df)),
        "first_utc": str(idx.min()), "last_utc": str(idx.max()),
        "regular_hourly": bool((idx.to_series().diff().dropna() == pd.Timedelta("1h")).all()),
        "expected_hours": int(len(full)),
        "missing_timestamps": int(len(missing_hours)),
        "missing_timestamp_range": [str(missing_hours.min()), str(missing_hours.max())] if len(missing_hours) else None,
        "nan_runs": gaps,
        "dewpoint_above_temp_rows": int((df["d2m_celsius"] > df["t2m_celsius"] + 0.01).sum()),
        "negative_precip_rows": int((precip < -1e-9).sum()),
        "precip_decreases_within_day": decreases,
        "precip_interpretation": "hourly totals" if decreases > 0 else "possibly accumulated since 00 UTC",
        "t2m_min_c": None if t is None else float(np.nanmin(t)),
        "hours_t2m_below_0c": None if t is None else int((t < 0).sum()),
        "has_coordinates": any(c in df.columns for c in ("latitude", "lat")),
    }


def load_s2_sample(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    for c in ("NDVI", "EVI"):
        if c not in df.columns:
            raise ValueError(f"Sentinel-2 sample missing {c}")
    return df


def qc_s2_sample(df: pd.DataFrame) -> dict:
    per_date = df.groupby("date")[["NDVI", "EVI"]].agg(["mean", "count"])
    return {
        "rows": int(len(df)),
        "unique_dates": int(df["date"].nunique()),
        "dates_with_multiple_scenes": int((df.groupby("date").size() > 1).sum()),
        "first_date": str(df["date"].min().date()), "last_date": str(df["date"].max().date()),
        "max_gap_days": int(df["date"].drop_duplicates().diff().dt.days.max()),
        "ndvi_range": [float(df.NDVI.min()), float(df.NDVI.max())],
        "evi_range": [float(df.EVI.min()), float(df.EVI.max())],
        "ndvi_peak_date": str(per_date[("NDVI", "mean")].idxmax().date()),
        "out_of_range_rows": int(((df[["NDVI", "EVI"]] < -1) | (df[["NDVI", "EVI"]] > 1)).any(axis=1).sum()),
        "has_cloud_or_pixel_count_columns": any(c.lower() in ("cloud", "cloud_pct", "pixel_count", "n_pixels") for c in df.columns),
    }


def s2_daily_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse same-day scenes (overlapping tiles/orbits) into one value per date."""
    return (df.groupby("date")[["NDVI", "EVI"]].mean()
              .assign(n_scenes=df.groupby("date").size()).reset_index())


if __name__ == "__main__":
    era5, s2 = load_era5_sample(sys.argv[1]), load_s2_sample(sys.argv[2])
    out = {"era5_sample": qc_era5_sample(era5, "2024-05-01", "2024-06-01"), "sentinel2_sample": qc_s2_sample(s2)}
    print(json.dumps(out, indent=2, ensure_ascii=False))
