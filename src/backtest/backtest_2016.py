"""2016 backtest: out-of-sample frost risk using 2025-calibrated thresholds.

Runs the full pipeline for the 2016 spring frost season and generates a
comparison table against 2025.

Prerequisites:
  - ERA5-Land data downloaded for 2016 (all vars + snow + preseason):
      python -m src.acquisition.era5_land_ee --project ID --season 2016
      python -m src.acquisition.era5_land_preseason --project ID --season 2016
      python -m src.acquisition.era5_land_snow --project ID --season 2016
  - 2016 preprocessing:
      python -m src.preprocessing.era5_preprocess --season 2016

Run:
  python -m src.backtest.backtest_2016 [--overwrite]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config.settings import load_config, project_path, season_config
from src.features.growth_stage import calibrate_thresholds

log = logging.getLogger(__name__)

SEASON_2016 = 2016
SEASON_2025 = 2025


def _load_2025_thresholds() -> dict[str, float]:
    """Load or recompute the 2025-calibrated GDD thresholds."""
    cfg = load_config()
    return calibrate_thresholds(cfg)


def run_pipeline(overwrite: bool = False) -> dict[str, Path]:
    """Run frost_events, growth_stage, and frost_risk for 2016."""
    from src.features.frost_events import run as run_frost_events
    from src.features.growth_stage import run as run_growth_stage
    from src.models.frost_risk import run as run_frost_risk

    sc = season_config(SEASON_2016)
    interim = project_path(sc["interim_file"])
    if not interim.exists():
        raise FileNotFoundError(
            f"Preprocessed file not found: {interim}\n"
            "Run:  python -m src.preprocessing.era5_preprocess --season 2016"
        )

    log.info("=== Phase 5 (2016): frost events ===")
    run_frost_events(overwrite=overwrite, season=SEASON_2016)

    log.info("=== Phase 7 (2016): growth stage (2025 thresholds, out-of-sample) ===")
    thresholds = _load_2025_thresholds()
    log.info("2025-calibrated thresholds: %s", thresholds)
    run_growth_stage(overwrite=overwrite, season=SEASON_2016,
                     thresholds_override=thresholds)

    log.info("=== Phase 9 (2016): frost risk ===")
    run_frost_risk(overwrite=overwrite, season=SEASON_2016)

    proc_dir = project_path(sc["processed_dir"])
    return {
        "frost_events": proc_dir / "frost_events.csv",
        "growth_stage": proc_dir / "growth_stage_daily.csv",
        "risk_cell": proc_dir / "risk_cell_night.csv",
        "risk_district": proc_dir / "risk_district_night.csv",
    }


def build_comparison_table() -> str:
    """Build 2016 vs 2025 comparison table for the key frost periods.

    Reports honestly: 2016 had ~40% sown area damaged; 2025 had little
    cereal damage reported.  Describe what the model shows, don't
    pre-write conclusions.
    """
    sc16 = season_config(SEASON_2016)
    sc25 = season_config(SEASON_2025)

    proc16 = project_path(sc16["processed_dir"])
    proc25 = project_path(sc25["processed_dir"])

    # Load district-night risk tables
    dist16 = pd.read_csv(proc16 / "risk_district_night.csv")
    dist25 = pd.read_csv(proc25 / "risk_district_night.csv")

    # Load cell-night for coldest-night detail
    cell16 = pd.read_csv(proc16 / "risk_cell_night.csv")
    cell25 = pd.read_csv(proc25 / "risk_cell_night.csv")

    lines = [
        "=" * 80,
        "COMPARISON TABLE: 2016 vs 2025 SPRING FROST — Sivas Province",
        "=" * 80,
        "",
        "Context:",
        "  2016: ~40% of sown wheat area damaged (Sivas Ziraat Odasi +",
        "        Provincial Directorate damage assessment). Cold night 21 April 2016.",
        "  2025: Little cereal damage reported from April 9–13 frost",
        "        (Governor, Minister; Ministry April note is ambiguous).",
        "",
        "Model: 2025-calibrated GDD thresholds applied UNCHANGED to 2016",
        "  (out-of-sample). No S2 phenology for 2016; green-up dates from",
        "  GDD prediction. Cereal mask: WorldCereal 2021 (same both years).",
        "",
    ]

    # Key frost periods for each season
    periods = {
        2016: [("April 20–22", "2016-04-20", "2016-04-22")],
        2025: [("April 9–13", "2025-04-09", "2025-04-13")],
    }

    risk_cols = ["risk_A", "risk_B", "risk_C"]
    risk_active = ["none_dormant", "none_no_exceedance", "low", "moderate", "high"]
    col_short = {"none_dormant": "dorm", "none_no_exceedance": "no_exc",
                 "low": "low", "moderate": "mod", "high": "HIGH"}

    for season, plist in periods.items():
        cell_df = cell16 if season == 2016 else cell25
        for pname, start, end in plist:
            lines.append("-" * 80)
            lines.append(f"Season {season} — {pname} ({start} to {end})")
            lines.append("-" * 80)

            spring = cell_df[
                (cell_df["night_date"] >= start) &
                (cell_df["night_date"] <= end) &
                (~cell_df["dormant"])
            ]
            if spring.empty:
                lines.append("  No spring frost cell-nights.")
                lines.append("")
                continue

            total_cereal = spring["cereal_area_km2"].sum()
            unique_cereal = spring.drop_duplicates(
                subset=["lat", "lon"])["cereal_area_km2"].sum()
            min_t2m = spring["min_t2m_c"].min()
            mean_snow = spring["snow_depth_cm"].mean()
            n_nights = spring["night_date"].nunique()

            # Dominant stage
            stages = spring["stage"].value_counts()
            dominant = stages.index[0]

            lines.append(f"  Frost nights: {n_nights}")
            lines.append(f"  Coldest t2m:  {min_t2m:.1f}\u00b0C")
            lines.append(f"  Mean snow:    {mean_snow:.1f} cm")
            lines.append(f"  Dominant stage: {dominant}")
            lines.append(f"  Unique cereal area in frost cells: {unique_cereal:.0f} km\u00b2")
            lines.append(f"  Cereal area \u00d7 nights: {total_cereal:.0f} km\u00b2\u00b7nights")
            lines.append("")

            # Province-wide shares
            hdr = f"  {'Baseline':<10}" + "".join(f"{col_short[lv]:>8}" for lv in risk_active)
            lines.append(hdr)
            lines.append("  " + "-" * (10 + 8 * len(risk_active)))

            for rc in risk_cols:
                shares = []
                for lv in risk_active:
                    area = spring.loc[spring[rc] == lv, "cereal_area_km2"].sum()
                    shares.append(area / total_cereal * 100 if total_cereal > 0 else 0)
                label = rc.replace("risk_", "")
                lines.append(f"  {label:<10}" + "".join(f"{s:>7.0f}%" for s in shares))

            # Also show best/worst for B and C
            for rc in ["risk_B_best", "risk_B_worst", "risk_C_best", "risk_C_worst"]:
                if rc in spring.columns:
                    shares = []
                    for lv in risk_active:
                        area = spring.loc[spring[rc] == lv, "cereal_area_km2"].sum()
                        shares.append(area / total_cereal * 100 if total_cereal > 0 else 0)
                    label = rc.replace("risk_", "")
                    lines.append(f"  {label:<10}" + "".join(f"{s:>7.0f}%" for s in shares))

            lines.append("")

            # Snow sensitivity detail
            for depth_cm in [5, 10, 20]:
                from src.models.frost_risk import apply_snow_rule
                risk_at_d = spring.apply(
                    lambda r, d=depth_cm: apply_snow_rule(r["risk_B"], r["snow_depth_cm"], d),
                    axis=1,
                )
                high_pct = spring.loc[risk_at_d == "high", "cereal_area_km2"].sum() / total_cereal * 100
                mod_pct = spring.loc[risk_at_d == "moderate", "cereal_area_km2"].sum() / total_cereal * 100
                lines.append(f"  C @{depth_cm}cm: high {high_pct:.0f}%, moderate {mod_pct:.0f}%")
            lines.append("")

    # Side-by-side summary
    lines.append("=" * 80)
    lines.append("SIDE-BY-SIDE SUMMARY")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"  {'Metric':<30} {'2016 (Apr 20-22)':<25} {'2025 (Apr 9-13)':<25}")
    lines.append("  " + "-" * 80)

    def _period_stats(cell_df, start, end):
        sp = cell_df[
            (cell_df["night_date"] >= start) &
            (cell_df["night_date"] <= end) &
            (~cell_df["dormant"])
        ]
        if sp.empty:
            return {"min_t2m": "N/A", "snow": "N/A", "stage": "N/A",
                    "A_high": "N/A", "B_high": "N/A", "C_high": "N/A"}
        total = sp["cereal_area_km2"].sum()
        return {
            "min_t2m": f"{sp['min_t2m_c'].min():.1f}\u00b0C",
            "snow": f"{sp['snow_depth_cm'].mean():.1f} cm",
            "stage": sp["stage"].value_counts().index[0],
            "A_high": f"{sp.loc[sp['risk_A']=='high','cereal_area_km2'].sum()/total*100:.0f}%",
            "B_high": f"{sp.loc[sp['risk_B']=='high','cereal_area_km2'].sum()/total*100:.0f}%",
            "C_high": f"{sp.loc[sp['risk_C']=='high','cereal_area_km2'].sum()/total*100:.0f}%",
        }

    s16 = _period_stats(cell16, "2016-04-20", "2016-04-22")
    s25 = _period_stats(cell25, "2025-04-09", "2025-04-13")

    for metric, k in [
        ("Coldest t2m", "min_t2m"),
        ("Mean snow depth", "snow"),
        ("Dominant stage", "stage"),
        ("A (temp only) high %", "A_high"),
        ("B (stage, no snow) high %", "B_high"),
        ("C (stage + snow) high %", "C_high"),
    ]:
        lines.append(f"  {metric:<30} {s16[k]:<25} {s25[k]:<25}")

    lines.append("")
    lines.append("Reported outcome:")
    lines.append("  2016: ~40% of sown wheat area damaged (Sivas Ziraat Odasi +")
    lines.append("        Provincial Directorate frost damage assessment)")
    lines.append("  2025: Little cereal damage reported from April frost")
    lines.append("")
    lines.append("NOTE: This comparison describes what the model outputs show.")
    lines.append("It does not prove causation. Differences in snow cover, growth")
    lines.append("stage, and temperature severity all contribute. The snow")
    lines.append("insulation assumption (5 cm) strongly affects the C baseline.")
    lines.append("")

    return "\n".join(lines) + "\n"


def main(overwrite: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    # Run the pipeline
    outputs = run_pipeline(overwrite=overwrite)
    log.info("Pipeline outputs: %s", {k: str(v) for k, v in outputs.items()})

    # Comparison table
    log.info("=== Building 2016 vs 2025 comparison ===")
    table = build_comparison_table()

    sc = season_config(SEASON_2016)
    metrics_dir = project_path(sc["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    comp_path = metrics_dir / "comparison_2016_vs_2025.txt"
    comp_path.write_text(table)
    log.info("Saved %s", comp_path)
    print(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    main(overwrite=args.overwrite)
