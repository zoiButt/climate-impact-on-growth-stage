"""Build the correction training dataset by merging station and ERA5 night data.

Joins station night minima (Step 1) with ERA5-Land night features (Step 2)
on (wmo, night_date). Splits into training (excl holdout years) and holdout
files. Target variable: station_min_c.

Run:  python -m src.correction.build_training
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config.settings import load_config, project_path

log = logging.getLogger(__name__)


def build(overwrite: bool = False) -> dict[str, Path]:
    """Merge station + ERA5 nights → training and holdout CSVs."""
    cfg = load_config()
    ccfg = cfg["correction"]
    external_dir = project_path(cfg["paths"]["external"])
    processed_dir = project_path(cfg["paths"]["processed"]) / "correction"
    processed_dir.mkdir(parents=True, exist_ok=True)

    training_years = set(ccfg["training_years"])
    holdout_years = set(ccfg["holdout_years"])

    outputs = {}

    for skey, scfg in ccfg["stations"].items():
        wmo = scfg["wmo"]

        # Load station night minima
        station_path = external_dir / f"station_nights_{wmo}.csv"
        if not station_path.exists():
            log.warning("Station file not found: %s — run station_data first", station_path)
            continue
        station_df = pd.read_csv(station_path, parse_dates=["night_date"])
        log.info("Station %s: %d nights", wmo, len(station_df))

        # Load ERA5 night features
        era5_path = external_dir / f"era5_station_nights_{wmo}.csv"
        if not era5_path.exists():
            log.warning("ERA5 file not found: %s — run era5_station_ee first", era5_path)
            continue
        era5_df = pd.read_csv(era5_path, parse_dates=["night_date"])
        log.info("ERA5 %s: %d nights", wmo, len(era5_df))

        # Inner join on (wmo, night_date)
        merged = pd.merge(
            station_df, era5_df,
            on=["wmo", "night_date", "year"],
            how="inner",
            suffixes=("_station", "_era5"),
        )
        log.info("Merged %s: %d nights (station=%d, era5=%d)",
                 wmo, len(merged), len(station_df), len(era5_df))

        if merged.empty:
            log.warning("No matched nights for %s", wmo)
            continue

        # Compute bias column (ERA5 - station, positive = warm bias)
        merged["era5_bias_c"] = merged["t2m_min_c"] - merged["station_min_c"]

        # Split
        train = merged[merged["year"].isin(training_years)].copy()
        holdout = merged[merged["year"].isin(holdout_years)].copy()

        log.info("  Training: %d nights (%d years)",
                 len(train), train["year"].nunique())
        log.info("  Holdout:  %d nights (%d years)",
                 len(holdout), holdout["year"].nunique())

        # Save
        train_path = processed_dir / f"train_{wmo}.csv"
        holdout_path = processed_dir / f"holdout_{wmo}.csv"

        for path, df, label in [
            (train_path, train, "training"),
            (holdout_path, holdout, "holdout"),
        ]:
            if path.exists() and not overwrite:
                log.info("Already exists: %s (use --overwrite)", path)
            else:
                df.to_csv(path, index=False)
                log.info("Saved %s %s: %d nights", label, path, len(df))
            outputs[f"{skey}_{label}"] = path

        # Summary stats
        if not train.empty:
            bias = train["era5_bias_c"]
            log.info("  Training bias: mean=%.2f, std=%.2f, min=%.2f, max=%.2f",
                     bias.mean(), bias.std(), bias.min(), bias.max())
            cold = train[train["station_min_c"] < ccfg["cold_night_threshold_c"]]
            if not cold.empty:
                log.info("  Cold nights (<%s°C): %d, bias mean=%.2f",
                         ccfg["cold_night_threshold_c"], len(cold),
                         cold["era5_bias_c"].mean())

    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    result = build(overwrite=args.overwrite)
    for name, path in result.items():
        print(f"  {name}: {path}")
