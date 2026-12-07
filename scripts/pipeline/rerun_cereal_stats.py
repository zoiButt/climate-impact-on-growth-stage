"""Re-run ONLY the cereal check stats using the asset + re-AND with 2021.

Does NOT touch per-date outputs. Writes updated cereal_check_2025.csv.

Usage:  python -m scripts.rerun_cereal_stats --project YOUR_PROJECT
"""
import argparse
import logging

import ee

from src.acquisition.sentinel2_ndvi import (
    _get_cereal_mask_2021,
    load_cereal_mask_from_asset,
    compute_cereal_check_stats,
    _build_district_fc,
)
from src.config.settings import load_config, project_path
from src.preprocessing.grid_districts import load_boundaries

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main(project: str):
    cfg = load_config()
    s2cfg = cfg["sentinel2"]

    ee.Initialize(project=project)

    _, districts_gdf = load_boundaries()
    districts_gdf = districts_gdf.to_crs("EPSG:4326")
    district_fc = _build_district_fc(districts_gdf)

    cereal_2021 = _get_cereal_mask_2021(cfg["cereal_mask"])

    asset_id = s2cfg["cereal_check"]["asset_id"]
    log.info("Loading asset: %s", asset_id)
    cereal_2025_asset = load_cereal_mask_from_asset(asset_id)

    log.info("Counting per-district stats at 10 m (count on selfMasked, re-AND with 2021)...")
    check_df = compute_cereal_check_stats(
        cereal_2021, cereal_2025_asset, district_fc, cfg["cereal_mask"],
    )

    # Print
    for _, row in check_df.iterrows():
        flag = " *** FAIL" if row["cereal_pixels_2025"] > row["cereal_pixels_2021"] else ""
        log.info("  %s: %d/%d kept (%.1f%%)%s",
                 row["district"], row["cereal_pixels_2025"],
                 row["cereal_pixels_2021"], row["kept_share"] * 100, flag)

    prov_kept = check_df["cereal_pixels_2025"].sum()
    prov_total = check_df["cereal_pixels_2021"].sum()
    log.info("Province: %d/%d kept (%.1f%%)",
             prov_kept, prov_total, 100 * prov_kept / prov_total if prov_total > 0 else 0)

    violations = check_df[check_df["cereal_pixels_2025"] > check_df["cereal_pixels_2021"]]
    if len(violations) > 0:
        log.error("FAIL: %d districts with kept > total!", len(violations))
        return

    log.info("ALL DISTRICTS: kept <= total ✓")

    dest = project_path(s2cfg["cereal_check"]["output_csv"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    check_df.to_csv(dest, index=False)
    log.info("Wrote %s", dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    args = ap.parse_args()
    main(args.project)
