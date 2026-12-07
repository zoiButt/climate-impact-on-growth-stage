"""Export cereal mask v2 in WorldCereal native CRS, verify, recount stats.

Steps:
  1. Get WorldCereal native crs + crsTransform.
  2. Recompute the 2025 cereal mask (AND-ed with 2021) on the fly.
  3. Export to sivas_cereal_mask_2025_v2 using crs + crsTransform (not scale).
  4. Verify: asset_v2=1 AND cereal_2021=0 for Merkez must be 0.
  5. Recount all 17 districts: count() on selfMasked, WC projection, 10 m.
  6. Write updated cereal_check_2025.csv.

Usage:  python -m scripts.export_v2_and_recount --project YOUR_PROJECT
"""
import argparse
import logging
import time

import ee
import geopandas as gpd
import pandas as pd
from shapely.geometry import mapping

from src.acquisition import manifest
from src.config.settings import load_config, project_path
from src.preprocessing.grid_districts import load_boundaries

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

from src.config.settings import get_ee_project

_ee_proj = get_ee_project() or "{EE_PROJECT}"
V2_ASSET_ID = f"projects/{_ee_proj}/assets/sivas_cereal_mask_2025_v2"


def main(project: str):
    cfg = load_config()
    s2cfg = cfg["sentinel2"]
    cm_cfg = cfg["cereal_mask"]

    ee.Initialize(project=project)

    # --- Boundaries ---
    _, districts_gdf = load_boundaries()
    districts_gdf = districts_gdf.to_crs("EPSG:4326")
    bounds = districts_gdf.total_bounds
    aoi = ee.Geometry.Rectangle(list(bounds))

    # Build district FeatureCollection
    features = []
    for _, row in districts_gdf.iterrows():
        geojson = mapping(row.geometry)
        feat = ee.Feature(ee.Geometry(geojson), {"district": row["district"]})
        features.append(feat)
    district_fc = ee.FeatureCollection(features)

    # --- WorldCereal 2021 ---
    coll = ee.ImageCollection(cm_cfg["ee_collection"])
    wc = coll.filter(ee.Filter.eq("product", cm_cfg["product"]))
    cereal_2021 = wc.select(cm_cfg["band"]).mosaic().eq(cm_cfg["cereal_value"])

    wc_proj = wc.first().select(cm_cfg["band"]).projection()
    wc_proj_info = wc_proj.getInfo()
    wc_crs = wc_proj_info["crs"]
    wc_transform = wc_proj_info["transform"]
    log.info("WorldCereal CRS: %s", wc_crs)
    log.info("WorldCereal crsTransform: %s", wc_transform)

    # --- Recompute 2025 cereal mask on the fly ---
    log.info("Recomputing 2025 cereal mask on-the-fly...")
    check = s2cfg["cereal_check"]

    s2_full = (
        ee.ImageCollection(s2cfg["sr_collection"])
        .filterBounds(aoi)
        .filterDate(s2cfg["start"], s2cfg["end"])
    )
    cs_plus = (
        ee.ImageCollection(s2cfg["cloud_score_collection"])
        .filterBounds(aoi)
        .filterDate(s2cfg["start"], s2cfg["end"])
    )
    s2_linked = s2_full.linkCollection(cs_plus, [s2cfg["cloud_score_band"]])

    def mask_clear_ndvi(image):
        cs = image.select(s2cfg["cloud_score_band"])
        cloud_ok = cs.gte(s2cfg["cloud_score_threshold"])
        snow_ok = image.select(s2cfg["scl_band"]).neq(s2cfg["scl_snow_value"])
        clear = cloud_ok.And(snow_ok)
        nir = image.select(s2cfg["nir_band"]).toFloat()
        red = image.select(s2cfg["red_band"]).toFloat()
        ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
        return ndvi.updateMask(clear)

    s2_peak = s2_linked.filterDate(check["peak_start"], check["peak_end"])
    peak_ndvi = s2_peak.map(mask_clear_ndvi).max().rename("peak_ndvi")

    s2_late = s2_linked.filterDate(check["late_start"], check["late_end"])
    late_ndvi = s2_late.map(mask_clear_ndvi).median().rename("late_ndvi")

    peak_ok = peak_ndvi.gte(check["peak_ndvi_min"])
    decline_ok = peak_ndvi.subtract(late_ndvi).gte(check["decline_from_peak"])
    cereal_2025 = peak_ok.And(decline_ok).And(cereal_2021).selfMask()

    # --- Export v2 asset in WorldCereal native CRS ---
    log.info("Exporting v2 asset: %s", V2_ASSET_ID)
    log.info("  crs=%s, crsTransform=%s", wc_crs, wc_transform)

    # Check if already exists
    try:
        ee.data.getAsset(V2_ASSET_ID)
        log.info("v2 asset already exists, skipping export")
    except ee.EEException:
        export_img = cereal_2025.unmask(0).toUint8().clip(aoi)

        task = ee.batch.Export.image.toAsset(
            image=export_img,
            description="sivas_cereal_mask_2025_v2",
            assetId=V2_ASSET_ID,
            region=aoi,
            crs=wc_crs,
            crsTransform=wc_transform,
            maxPixels=1e10,
        )
        task.start()
        log.info("Export task started, polling...")

        while True:
            status = task.status()
            state = status["state"]
            if state == "COMPLETED":
                log.info("Export completed!")
                break
            elif state in ("FAILED", "CANCELLED"):
                msg = status.get("error_message", "unknown")
                log.error("Export %s: %s", state, msg)
                return
            else:
                log.info("  status: %s ...", state)
                time.sleep(30)

    # --- Verify: leak check on v2 ---
    log.info("--- LEAK CHECK on v2 asset ---")
    asset_v2 = ee.Image(V2_ASSET_ID)
    asset_v2_ones = asset_v2.selfMask()

    merkez = districts_gdf[districts_gdf["district"].str.contains("Merkez", case=False)]
    merkez_geom = ee.Geometry(mapping(merkez.iloc[0].geometry))

    leak = asset_v2_ones.updateMask(cereal_2021.Not())
    leak_count = leak.reduceRegion(
        reducer=ee.Reducer.count(),
        geometry=merkez_geom,
        crs=wc_proj,
        scale=10,
        tileScale=8,
        maxPixels=1e10,
    ).getInfo()
    leak_n = list(leak_count.values())[0] if leak_count else "?"
    log.info("Merkez leak (v2=1 AND 2021=0): %s", leak_n)
    if leak_n != 0:
        log.error("LEAK CHECK FAILED — stopping")
        return

    log.info("LEAK CHECK PASSED")

    # --- Recount all districts: count() on selfMasked, WC projection ---
    log.info("--- Recounting all districts at 10 m, WC projection ---")

    # Two-band image: v2 selfMasked + 2021 selfMasked
    # Use reduceRegions with count on each band separately
    # (count counts non-masked pixels)

    count_img = (
        asset_v2_ones.rename("kept_2025")
        .addBands(cereal_2021.selfMask().rename("total_2021"))
    )

    reduced = count_img.reduceRegions(
        collection=district_fc,
        reducer=ee.Reducer.count().forEachBand(count_img),
        crs=wc_proj,
        scale=10,
        tileScale=8,
    ).getInfo()

    rows = []
    for feat in reduced["features"]:
        p = feat["properties"]
        kept = p.get("kept_2025", 0) or 0
        total = p.get("total_2021", 0) or 0
        rows.append({
            "district": p["district"],
            "cereal_pixels_2021": int(total),
            "cereal_pixels_2025": int(kept),
            "kept_share": round(kept / total, 4) if total > 0 else 0.0,
        })

    df = pd.DataFrame(rows).sort_values("district").reset_index(drop=True)

    # Print results
    for _, row in df.iterrows():
        flag = " *** FAIL" if row["cereal_pixels_2025"] > row["cereal_pixels_2021"] else ""
        log.info("  %s: %d/%d kept (%.1f%%)%s",
                 row["district"], row["cereal_pixels_2025"],
                 row["cereal_pixels_2021"], row["kept_share"] * 100, flag)

    prov_kept = df["cereal_pixels_2025"].sum()
    prov_total = df["cereal_pixels_2021"].sum()
    log.info("Province: %d/%d kept (%.1f%%)",
             prov_kept, prov_total, 100 * prov_kept / prov_total if prov_total > 0 else 0)

    # Sanity: kept <= total for all
    violations = df[df["cereal_pixels_2025"] > df["cereal_pixels_2021"]]
    if len(violations) > 0:
        log.error("FAIL: %d districts have kept > total!", len(violations))
        for _, v in violations.iterrows():
            log.error("  %s: %d > %d", v["district"], v["cereal_pixels_2025"], v["cereal_pixels_2021"])
    else:
        log.info("ALL DISTRICTS: kept <= total ✓")

    # --- Write CSV ---
    dest = project_path(s2cfg["cereal_check"]["output_csv"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    log.info("Wrote %s", dest)

    # --- Record v2 asset in manifest ---
    manifest.record_asset(
        V2_ASSET_ID,
        source="Sentinel-2 2025 cereal behavior check (per-pixel, Cloud Score+ masked)",
        note=(
            "v2: exported in WorldCereal native CRS/transform to eliminate grid-alignment artefacts. "
            "Binary mask: 1 = passes 2025 cereal check, 0 = other."
        ),
        replaces="projects/<your-ee-project-id>/assets/sivas_cereal_mask_2025 (v1, EPSG:4326 10m grid mismatch)",
        peak_window=f"{check['peak_start']} to {check['peak_end']}",
        late_window=f"{check['late_start']} to {check['late_end']}",
        wc_crs=wc_crs,
        wc_transform=str(wc_transform),
    )
    log.info("Recorded v2 asset in manifest")

    # --- Note about v1 per-date outputs ---
    log.info("")
    log.info("NOTE: The current per-date NDVI outputs (sentinel2_ndvi_district.csv)")
    log.info("were produced with v1 asset (EPSG:4326 10m grid, slight mismatch with WC).")
    log.info("At 100m reduction scale the effect on district NDVI means is negligible,")
    log.info("but the cereal_check_2025.csv stats have now been corrected using v2.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    args = ap.parse_args()
    main(args.project)
