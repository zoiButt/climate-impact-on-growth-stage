"""Phase 8b: NDVI phenology detection per district.

Reads the per-district NDVI time series from sentinel2_ndvi, smooths it,
and detects green-up / peak / senescence / end-of-season dates per district.

"End of season" = sharpest NDVI decline after senescence onset, marking
maturity/drying — NOT combine harvest (Ministry reports Sivas harvest in July).

The cereal behavior check is done per-pixel in Earth Engine
(sentinel2_ndvi.py), NOT here.

Produces:
  data/processed/ndvi_phenology.csv    — per district: greenup, peak, senescence, end_of_season dates
  outputs/figures/ndvi_phenology_*.png — per-district NDVI curves with phenology dates

Run:  python -m src.features.ndvi_phenology [--overwrite]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config.settings import load_config, project_path

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Smoothing
# ------------------------------------------------------------------

def smooth_series(values: np.ndarray, cfg: dict) -> np.ndarray:
    """Smooth NDVI time series using configured method."""
    method = cfg["smoothing_method"]
    if method == "savgol":
        from scipy.signal import savgol_filter
        window = min(cfg["savgol_window"], len(values))
        if window % 2 == 0:
            window = max(window - 1, 3)
        if len(values) < window:
            return values.copy()
        poly = min(cfg["savgol_polyorder"], window - 1)
        return savgol_filter(values, window, poly)
    raise ValueError(f"Unknown smoothing method: {method}")


# ------------------------------------------------------------------
# Phenology detection (pure functions)
# ------------------------------------------------------------------

def detect_greenup(dates: np.ndarray, ndvi: np.ndarray, threshold: float) -> str | None:
    """First date where smoothed NDVI crosses threshold on ascending limb.

    Source: White, M.A., Thornton, P.E. and Running, S.W., 1997.
    "A continental phenology model for monitoring vegetation responses
    to interannual climatic variability." Global Biogeochemical Cycles.
    """
    spring_mask = np.array([
        1 <= pd.Timestamp(d).month <= 6 for d in dates
    ])
    for i in range(1, len(ndvi)):
        if spring_mask[i] and ndvi[i - 1] < threshold <= ndvi[i]:
            return str(dates[i])
    return None


def detect_peak(dates: np.ndarray, ndvi: np.ndarray) -> str | None:
    """Date of maximum smoothed NDVI (simple maximum)."""
    if len(ndvi) == 0:
        return None
    idx = int(np.argmax(ndvi))
    return str(dates[idx])


def detect_senescence(
    dates: np.ndarray, ndvi: np.ndarray, peak_idx: int, decline: float,
) -> str | None:
    """First date after peak where NDVI drops by `decline` from peak value."""
    if peak_idx is None or peak_idx >= len(ndvi) - 1:
        return None
    peak_val = ndvi[peak_idx]
    for i in range(peak_idx + 1, len(ndvi)):
        if peak_val - ndvi[i] >= decline:
            return str(dates[i])
    return None


def detect_end_of_season(
    dates: np.ndarray, ndvi: np.ndarray, senescence_idx: int | None,
) -> str | None:
    """Date of sharpest single-step NDVI drop after senescence onset.

    Empirical marker: maturity/drying, NOT combine harvest.
    Ministry reports Sivas harvest in July; this NDVI drop is typically June.
    """
    start = senescence_idx if senescence_idx is not None else 0
    if start >= len(ndvi) - 1:
        return None
    diffs = np.diff(ndvi[start:])
    if len(diffs) == 0:
        return None
    min_idx = int(np.argmin(diffs))
    return str(dates[start + min_idx + 1])


def detect_phenology_for_district(
    dates: np.ndarray, ndvi: np.ndarray, cfg: dict,
) -> dict:
    """Detect all phenology dates for a single district's NDVI series."""
    smoothed = smooth_series(ndvi, cfg)

    greenup = detect_greenup(dates, smoothed, cfg["greenup_ndvi_threshold"])

    peak_date = detect_peak(dates, smoothed)
    peak_idx = int(np.argmax(smoothed)) if len(smoothed) > 0 else None

    sen_decline = cfg["senescence_decline"]
    senescence = detect_senescence(dates, smoothed, peak_idx, sen_decline)
    sen_idx = None
    if senescence is not None:
        matches = np.where(dates == senescence)[0]
        sen_idx = int(matches[0]) if len(matches) > 0 else None

    end_of_season = detect_end_of_season(dates, smoothed, sen_idx)

    return {
        "greenup_date": greenup,
        "peak_date": peak_date,
        "peak_ndvi": round(float(smoothed[peak_idx]), 4) if peak_idx is not None else None,
        "senescence_date": senescence,
        "end_of_season_date": end_of_season,
    }


# ------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------

def plot_phenology(
    df: pd.DataFrame, pheno_df: pd.DataFrame, out_dir: Path,
) -> list[Path]:
    """Plot per-district NDVI time series with phenology dates marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    districts = sorted(df["district"].unique())
    cfg = load_config()["sentinel2"]["phenology"]

    frost_start = pd.Timestamp("2025-04-09")
    frost_end = pd.Timestamp("2025-04-13")

    for district in districts:
        ddf = df[df["district"] == district].sort_values("date")
        if ddf.empty:
            continue

        dates = pd.to_datetime(ddf["date"])
        ndvi = ddf["ndvi_mean"].values

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(dates, ndvi, "o-", markersize=2, linewidth=0.8, color="green", alpha=0.7,
                label="NDVI (raw)")

        smoothed = smooth_series(ndvi, cfg)
        ax.plot(dates, smoothed, "-", linewidth=1.5, color="darkgreen", label="NDVI (smoothed)")

        # Mark phenology dates
        prow = pheno_df[pheno_df["district"] == district]
        if not prow.empty:
            prow = prow.iloc[0]
            markers = {
                "greenup_date": ("^", "lime", "Green-up"),
                "peak_date": ("*", "red", "Peak"),
                "senescence_date": ("v", "orange", "Senescence"),
                "end_of_season_date": ("x", "brown", "End of season"),
            }
            for col, (marker, color, label) in markers.items():
                val = prow.get(col)
                if pd.notna(val):
                    d = pd.Timestamp(val)
                    closest_idx = (dates - d).abs().argmin()
                    ax.plot(d, smoothed[closest_idx], marker, color=color,
                            markersize=10, label=label, zorder=5)

        ax.axvspan(frost_start, frost_end, alpha=0.15, color="blue",
                   label="April 9\u201313 frost")
        ax.set_xlabel("Date")
        ax.set_ylabel("NDVI")
        ax.set_title(f"NDVI phenology: {district}")
        ax.legend(fontsize=7, loc="upper left")
        ax.set_ylim(-0.1, 1.0)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        out_path = out_dir / f"ndvi_phenology_{district.replace(' ', '_').lower()}.png"
        fig.savefig(out_path, dpi=120)
        plt.close()
        paths.append(out_path)

    # Province-wide mean
    prov = df.groupby("date").agg(ndvi_mean=("ndvi_mean", "mean")).reset_index()
    prov["date"] = pd.to_datetime(prov["date"])
    prov = prov.sort_values("date")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(prov["date"], prov["ndvi_mean"], "o-", markersize=2, color="green", alpha=0.7)
    if len(prov) >= 5:
        smoothed_prov = smooth_series(
            prov["ndvi_mean"].values,
            {"smoothing_method": "savgol", "savgol_window": 5, "savgol_polyorder": 2},
        )
        ax.plot(prov["date"], smoothed_prov, "-", linewidth=2, color="darkgreen",
                label="Smoothed mean")
    ax.axvspan(frost_start, frost_end, alpha=0.15, color="blue",
               label="April 9\u201313 frost")
    ax.set_xlabel("Date")
    ax.set_ylabel("NDVI (province mean)")
    ax.set_title("Sivas Province: Mean NDVI over 2025 cereal mask")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    prov_path = out_dir / "ndvi_phenology_province_mean.png"
    fig.savefig(prov_path, dpi=120)
    plt.close()
    paths.append(prov_path)

    log.info("Saved %d phenology plots to %s", len(paths), out_dir)
    return paths


# ------------------------------------------------------------------
# Orchestrator
# ------------------------------------------------------------------

def run(overwrite: bool = False) -> dict[str, Path]:
    cfg = load_config()
    s2cfg = cfg["sentinel2"]
    pheno_cfg = s2cfg["phenology"]

    dest_pheno = project_path(s2cfg["phenology_csv"])

    if dest_pheno.exists() and not overwrite:
        log.info("Output exists (use --overwrite to replace)")
        return {"phenology": dest_pheno}

    # Load NDVI data
    ndvi_path = project_path(s2cfg["output_csv"])
    if not ndvi_path.exists():
        raise FileNotFoundError(
            f"NDVI data not found: {ndvi_path}. Run sentinel2_ndvi first."
        )
    df = pd.read_csv(ndvi_path)
    log.info("Loaded %d NDVI rows from %s", len(df), ndvi_path.name)

    districts = sorted(df["district"].unique())

    # --- Phenology detection ---
    pheno_rows = []
    for district in districts:
        ddf = df[df["district"] == district].sort_values("date")
        if len(ddf) < 5:
            log.warning("District %s has only %d observations, skipping phenology",
                        district, len(ddf))
            continue

        dates = ddf["date"].values
        ndvi = ddf["ndvi_mean"].values

        result = detect_phenology_for_district(dates, ndvi, pheno_cfg)
        result["district"] = district
        result["n_observations"] = len(ddf)
        pheno_rows.append(result)

    pheno_df = pd.DataFrame(pheno_rows)
    dest_pheno.parent.mkdir(parents=True, exist_ok=True)
    pheno_df.to_csv(dest_pheno, index=False)
    log.info("Wrote %s \u2014 %d districts", dest_pheno.name, len(pheno_df))

    # --- Plots ---
    fig_dir = project_path("outputs/figures")
    plot_phenology(df, pheno_df, fig_dir)

    # Log summary
    for _, row in pheno_df.iterrows():
        log.info("  %s: green-up=%s  peak=%s (%.3f)  senescence=%s  end_of_season=%s",
                 row["district"],
                 row.get("greenup_date", "?"),
                 row.get("peak_date", "?"),
                 row.get("peak_ndvi", 0),
                 row.get("senescence_date", "?"),
                 row.get("end_of_season_date", "?"))

    return {"phenology": dest_pheno}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run(overwrite=args.overwrite)
