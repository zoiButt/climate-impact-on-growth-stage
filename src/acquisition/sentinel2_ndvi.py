"""Phase 8: Sentinel-2 NDVI/EVI time series over the cereal mask, per district.

Steps:
  1. Build a 2025 cereal mask (per-pixel behavior check in EE):
     peak NDVI (Apr 15 – Jul 15) >= 0.35 AND (peak - Aug median) >= 0.15
     AND 2021 WorldCereal cereal pixel.
     Export as a persistent EE asset; download a viewing-only GeoTIFF.
  2. Build cereal mask for per-date use: v2 asset AND cereal_2021 (re-AND
     eliminates border pixels leaked during asset export NN resampling).
  3. Server-side batch: map over all S2 dates, composite, reduceRegions,
     export as one CSV via Export.table.toDrive, then download locally.

Produces:
  EE asset (config: cereal_check.asset_id)        — persistent mask
  data/external/sivas_cereal_check_2025_100m.tif   — viewing-only mask
  data/processed/cereal_check_2025.csv             — kept share per district
  data/processed/sentinel2_ndvi_district.csv       — per date/district NDVI/EVI

Run:  python -m src.acquisition.sentinel2_ndvi --project YOUR_GCP_PROJECT_ID [--overwrite]
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd
from shapely.geometry import mapping

from src.acquisition import manifest
from src.config.settings import load_config, project_path
from src.preprocessing.grid_districts import load_boundaries

log = logging.getLogger(__name__)

# ------------------------------------------------------------------
# EE helpers
# ------------------------------------------------------------------

def _get_s2_collection(cfg: dict, aoi: ee.Geometry) -> ee.ImageCollection:
    """Filtered S2 SR collection with Cloud Score+ linked."""
    s2 = (
        ee.ImageCollection(cfg["sr_collection"])
        .filterBounds(aoi)
        .filterDate(cfg["start"], cfg["end"])
    )
    cs_plus = (
        ee.ImageCollection(cfg["cloud_score_collection"])
        .filterBounds(aoi)
        .filterDate(cfg["start"], cfg["end"])
    )
    return s2.linkCollection(cs_plus, [cfg["cloud_score_band"]])


def _get_cereal_mask_2021(cfg_cereal: dict) -> ee.Image:
    """Binary cereal mask from WorldCereal 2021."""
    coll = ee.ImageCollection(cfg_cereal["ee_collection"])
    wc = coll.filter(ee.Filter.eq("product", cfg_cereal["product"]))
    img = wc.select(cfg_cereal["band"]).mosaic()
    return img.eq(cfg_cereal["cereal_value"])


def _mask_clear_snow(image: ee.Image, cfg: dict) -> ee.Image:
    """Apply Cloud Score+ and SCL snow mask, return NDVI image (masked)."""
    cs = image.select(cfg["cloud_score_band"])
    cloud_ok = cs.gte(cfg["cloud_score_threshold"])
    snow_ok = image.select(cfg["scl_band"]).neq(cfg["scl_snow_value"])
    clear = cloud_ok.And(snow_ok)

    nir = image.select(cfg["nir_band"]).toFloat()
    red = image.select(cfg["red_band"]).toFloat()
    ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
    return ndvi.updateMask(clear)


# ------------------------------------------------------------------
# Step 1: Per-pixel 2025 cereal behavior check
# ------------------------------------------------------------------

def build_cereal_mask_2025(
    project: str, cfg: dict, cfg_cereal: dict, aoi: ee.Geometry,
) -> tuple[ee.Image, ee.Image, ee.Image]:
    """Build per-pixel 2025 cereal mask in EE.

    Returns (ee.Image binary mask, peak_ndvi, late_ndvi).
    """
    check = cfg["cereal_check"]
    cereal_2021 = _get_cereal_mask_2021(cfg_cereal)

    s2_full = _get_s2_collection(cfg, aoi)

    s2_peak = s2_full.filterDate(check["peak_start"], check["peak_end"])
    peak_ndvi = s2_peak.map(
        lambda img: _mask_clear_snow(img, cfg)
    ).max().rename("peak_ndvi")

    s2_late = s2_full.filterDate(check["late_start"], check["late_end"])
    late_ndvi = s2_late.map(
        lambda img: _mask_clear_snow(img, cfg)
    ).median().rename("late_ndvi")

    peak_ok = peak_ndvi.gte(check["peak_ndvi_min"])
    decline_ok = peak_ndvi.subtract(late_ndvi).gte(check["decline_from_peak"])
    cereal_2025 = peak_ok.And(decline_ok).And(cereal_2021).selfMask()

    return cereal_2025, peak_ndvi, late_ndvi


# ------------------------------------------------------------------
# Asset export / load
# ------------------------------------------------------------------

def _asset_exists(asset_id: str) -> bool:
    """Check whether an EE asset already exists."""
    try:
        ee.data.getAsset(asset_id)
        return True
    except ee.EEException:
        return False


def export_cereal_mask_asset(
    cereal_2025: ee.Image, aoi: ee.Geometry, cfg: dict,
    cfg_cereal: dict, overwrite: bool = False,
) -> str:
    """Export the 2025 cereal mask as an EE asset in the WorldCereal native
    CRS and pixel grid (crs + crsTransform, NOT crs + scale).

    Returns the asset ID.
    """
    check = cfg["cereal_check"]
    asset_id = check["asset_id"]

    if _asset_exists(asset_id):
        if not overwrite:
            log.info("EE asset already exists: %s (use --overwrite to replace)", asset_id)
            return asset_id
        log.info("Deleting existing asset for overwrite: %s", asset_id)
        ee.data.deleteAsset(asset_id)

    wc_coll = ee.ImageCollection(cfg_cereal["ee_collection"])
    wc_proj = (
        wc_coll.filter(ee.Filter.eq("product", cfg_cereal["product"]))
        .first()
        .select(cfg_cereal["band"])
        .projection()
    )
    wc_proj_info = wc_proj.getInfo()
    wc_crs = wc_proj_info["crs"]
    wc_transform = wc_proj_info["transform"]

    export_img = cereal_2025.unmask(0).toUint8().clip(aoi)

    task = ee.batch.Export.image.toAsset(
        image=export_img,
        description="sivas_cereal_mask_2025",
        assetId=asset_id,
        region=aoi,
        crs=wc_crs,
        crsTransform=wc_transform,
        maxPixels=1e10,
    )
    task.start()
    log.info("Started EE export task → %s (crs=%s)", asset_id, wc_crs)

    _poll_task(task)

    manifest.record_asset(
        asset_id,
        source="Sentinel-2 2025 cereal behavior check (per-pixel, Cloud Score+ masked)",
        note=(
            "Binary mask: 1 = passes 2025 cereal check, 0 = other. "
            f"Exported in WorldCereal native CRS ({wc_crs}) with crsTransform."
        ),
        peak_window=f"{check['peak_start']} to {check['peak_end']}",
        late_window=f"{check['late_start']} to {check['late_end']}",
        wc_crs=wc_crs,
        wc_transform=str(wc_transform),
    )

    return asset_id


def load_cereal_mask_from_asset(asset_id: str) -> ee.Image:
    """Load the 2025 cereal mask from a persistent EE asset."""
    return ee.Image(asset_id).selfMask()


def _poll_task(task, interval: int = 30) -> dict:
    """Poll an EE batch task until it completes. Raises on failure."""
    while True:
        status = task.status()
        state = status["state"]
        if state == "COMPLETED":
            log.info("EE task completed: %s", status.get("description", ""))
            return status
        elif state in ("FAILED", "CANCELLED"):
            msg = status.get("error_message", "unknown error")
            raise RuntimeError(f"EE task {state}: {msg}")
        else:
            log.info("EE task status: %s ...", state)
            time.sleep(interval)


# ------------------------------------------------------------------
# GeoTIFF download (viewing only, never blocks pipeline)
# ------------------------------------------------------------------

def download_cereal_check_tif(
    cereal_2025: ee.Image, aoi: ee.Geometry, cfg: dict,
    overwrite: bool = False,
) -> Path | None:
    """Download the 2025 cereal check mask as a viewing-only GeoTIFF.

    Never blocks the pipeline: on failure, logs a warning and returns None.
    """
    import urllib.error
    import urllib.request

    dest = project_path(cfg["cereal_check"]["output_tif"])
    if dest.exists() and not overwrite:
        log.info("Cereal check TIF exists: %s", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)

    for scale in [cfg["reduce_scale_m"], 250]:
        try:
            url = cereal_2025.unmask(0).clip(aoi).getDownloadURL({
                "scale": scale,
                "region": aoi,
                "format": "GEO_TIFF",
                "crs": "EPSG:4326",
            })
            tmp = dest.with_suffix(".tif.part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)

            manifest.record(
                dest,
                source="Sentinel-2 2025 cereal behavior check (Cloud Score+ masked)",
                note=f"Viewing only. 1 = passes check, 0 = other. {scale} m scale.",
                peak_window=f"{cfg['cereal_check']['peak_start']} to {cfg['cereal_check']['peak_end']}",
                late_window=f"{cfg['cereal_check']['late_start']} to {cfg['cereal_check']['late_end']}",
            )
            log.info("Wrote cereal check TIF: %s (%.1f MB, %d m)",
                     dest.name, dest.stat().st_size / 1e6, scale)
            return dest

        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            log.warning(
                "HTTP %d downloading cereal TIF at %d m: %s — %s",
                exc.code, scale, exc.reason, body,
            )
        except Exception as exc:
            log.warning("Failed to download cereal TIF at %d m: %s", scale, exc)

    log.warning("Could not download cereal check TIF (non-blocking, continuing pipeline)")
    return None


def compute_cereal_check_stats(
    cereal_2021: ee.Image, cereal_2025: ee.Image,
    district_fc: ee.FeatureCollection, cfg_cereal: dict,
) -> pd.DataFrame:
    """Per-district: count 2021 pixels, count 2025-kept pixels, compute share.

    Uses Reducer.count() on selfMasked images at 10 m.  The cereal_2025
    image (typically loaded from the asset) is re-AND-ed with cereal_2021
    to eliminate any border pixels that leaked during the asset export's
    nearest-neighbor resampling to a different pixel grid.
    """
    cereal_2025_clean = cereal_2025.selfMask().And(cereal_2021).selfMask()

    count_img = (
        cereal_2025_clean.rename("kept_2025")
        .addBands(cereal_2021.selfMask().rename("total_2021"))
    )

    district_list = district_fc.toList(district_fc.size())
    n_districts = district_fc.size().getInfo()
    batch_size = 4
    all_features = []
    for start in range(0, n_districts, batch_size):
        end = min(start + batch_size, n_districts)
        batch_fc = ee.FeatureCollection(district_list.slice(start, end))
        batch_result = count_img.reduceRegions(
            collection=batch_fc,
            reducer=ee.Reducer.count().forEachBand(count_img),
            scale=10,
            tileScale=16,
        ).getInfo()
        all_features.extend(batch_result["features"])
        log.info("  Stats batch %d–%d of %d done", start + 1, end, n_districts)

    rows = []
    for feat in all_features:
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
    return df


# ------------------------------------------------------------------
# Step 2: Server-side per-date NDVI/EVI batch export
# ------------------------------------------------------------------

def _build_server_side_fc(
    s2: ee.ImageCollection, cfg: dict,
    cereal_mask: ee.Image, district_fc: ee.FeatureCollection,
    scale: int,
) -> ee.FeatureCollection:
    """Build a FeatureCollection of per-date, per-district NDVI/EVI stats
    entirely server-side.

    For each distinct S2 date:
      1. Filter to that day, apply cloud+snow mask, compute NDVI/EVI.
      2. Mask to cereal_mask, mean() to get daily composite.
      3. reduceRegions over 17 districts → mean NDVI, mean EVI.
      4. Separate reduceRegions for clear-pixel and cereal-pixel sums.
      5. Merge counts into each Feature, stamp date property.

    Returns one flat FeatureCollection (n_dates × 17 features).
    """
    cs_band = cfg["cloud_score_band"]
    cs_thresh = cfg["cloud_score_threshold"]
    scl_band = cfg["scl_band"]
    scl_snow = cfg["scl_snow_value"]
    nir_band = cfg["nir_band"]
    red_band = cfg["red_band"]
    blue_band = cfg["blue_band"]

    # Distinct dates as ee.List of ee.String
    date_list = (
        s2.aggregate_array("system:time_start")
        .map(lambda t: ee.Date(t).format("YYYY-MM-dd"))
        .distinct()
        .sort()
    )

    def process_one_date(date_str):
        date_str = ee.String(date_str)
        next_date = ee.Date(date_str).advance(1, "day").format("YYYY-MM-dd")
        daily = s2.filterDate(date_str, next_date)

        def process_image(image):
            cs = image.select(cs_band)
            cloud_ok = cs.gte(cs_thresh)
            snow_ok = image.select(scl_band).neq(scl_snow)
            clear = cloud_ok.And(snow_ok)

            nir = image.select(nir_band).toFloat()
            red = image.select(red_band).toFloat()
            blue = image.select(blue_band).toFloat()

            ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
            evi = (
                nir.subtract(red).multiply(2.5)
                .divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(10000))
                .rename("evi")
            )

            combined = clear.And(cereal_mask)
            ndvi_m = ndvi.updateMask(combined)
            evi_m = evi.updateMask(combined)

            clear_cereal = clear.And(cereal_mask).rename("clear_cereal").unmask(0)
            cereal_band = cereal_mask.rename("cereal").unmask(0)

            return ndvi_m.addBands(evi_m).addBands(clear_cereal).addBands(cereal_band)

        composite = daily.map(process_image).mean()

        # Reduce NDVI/EVI means
        ndvi_evi_fc = composite.select(["ndvi", "evi"]).reduceRegions(
            collection=district_fc,
            reducer=ee.Reducer.mean(),
            scale=scale,
            tileScale=4,
        )

        # Reduce clear/cereal counts
        counts_fc = composite.select(["clear_cereal", "cereal"]).reduceRegions(
            collection=district_fc,
            reducer=ee.Reducer.sum().forEachBand(
                composite.select(["clear_cereal", "cereal"])
            ),
            scale=scale,
            tileScale=4,
        )

        # Build a lookup from counts (as a dictionary keyed by district)
        # EE doesn't support dict lookups easily, so we join the two FCs.
        # Use ee.Join.inner with a district equality filter.
        join_filter = ee.Filter.equals(leftField="district", rightField="district")
        joined = ee.Join.inner("ndvi_evi", "counts").apply(ndvi_evi_fc, counts_fc, join_filter)

        def merge_properties(feat):
            feat = ee.Feature(feat)
            left = ee.Feature(feat.get("ndvi_evi"))
            right = ee.Feature(feat.get("counts"))
            clear_n = ee.Number(right.get("clear_cereal")).max(0)
            cereal_n = ee.Number(right.get("cereal")).max(0)
            clear_share = ee.Algorithms.If(
                cereal_n.gt(0),
                clear_n.divide(cereal_n).multiply(10000).round().divide(10000),
                0,
            )
            return ee.Feature(left.geometry(), {
                "date": date_str,
                "district": left.get("district"),
                "ndvi_mean": left.get("ndvi"),
                "evi_mean": left.get("evi"),
                "clear_pixel_count": clear_n.toInt(),
                "cereal_pixel_count": cereal_n.toInt(),
                "clear_share": clear_share,
            })

        return ee.FeatureCollection(joined.map(merge_properties))

    # Map over all dates, flatten into one FC
    all_fcs = date_list.map(process_one_date)
    return ee.FeatureCollection(all_fcs).flatten()


def export_ndvi_table_asset(
    result_fc: ee.FeatureCollection, asset_id: str,
    overwrite: bool = False,
) -> ee.batch.Task:
    """Export the NDVI/EVI FeatureCollection as an EE table asset.

    Returns the started task (caller should poll with _poll_task).
    """
    if _asset_exists(asset_id):
        if not overwrite:
            log.info("NDVI table asset already exists: %s", asset_id)
            return None
        log.info("Deleting existing table asset: %s", asset_id)
        ee.data.deleteAsset(asset_id)

    task = ee.batch.Export.table.toAsset(
        collection=result_fc,
        description="sivas_s2_ndvi_district_v2",
        assetId=asset_id,
    )
    task.start()
    log.info("Started table export → %s", asset_id)
    return task


def download_table_asset_csv(asset_id: str, dest: Path) -> Path:
    """Download a table asset as CSV using ee.data.computeFeatures / getInfo.

    For tables with ~4000 rows (232 dates × 17 districts) this is fast.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    fc = ee.FeatureCollection(asset_id)
    # Select only the columns we need (drop .geo and system:index)
    selectors = [
        "date", "district", "ndvi_mean", "evi_mean",
        "clear_pixel_count", "cereal_pixel_count", "clear_share",
    ]

    # Use getDownloadURL for CSV — works without Drive credentials
    url = fc.getDownloadURL(filetype="csv", selectors=selectors)

    import urllib.request
    tmp = dest.with_suffix(".csv.part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    log.info("Downloaded table asset as CSV: %s", dest)
    return dest


def _build_district_fc(districts_gdf: gpd.GeoDataFrame) -> ee.FeatureCollection:
    features = []
    for _, row in districts_gdf.iterrows():
        geojson = mapping(row.geometry)
        feat = ee.Feature(ee.Geometry(geojson), {"district": row["district"]})
        features.append(feat)
    return ee.FeatureCollection(features)


# ------------------------------------------------------------------
# Orchestrator
# ------------------------------------------------------------------

def run(project: str, overwrite: bool = False) -> dict[str, Path]:
    cfg = load_config()
    s2cfg = cfg["sentinel2"]
    dest_csv = project_path(s2cfg["output_csv"])
    dest_check = project_path(s2cfg["cereal_check"]["output_csv"])
    scale = s2cfg["reduce_scale_m"]

    if dest_csv.exists() and dest_check.exists() and not overwrite:
        log.info("Output files exist (use --overwrite to replace)")
        return {"ndvi_csv": dest_csv, "cereal_check": dest_check}

    ee.Initialize(project=project)

    # Load boundaries
    _, districts_gdf = load_boundaries()
    districts_gdf = districts_gdf.to_crs("EPSG:4326")
    district_fc = _build_district_fc(districts_gdf)
    bounds = districts_gdf.total_bounds
    aoi = ee.Geometry.Rectangle(list(bounds))

    # --- Step 1: 2025 cereal mask ---
    asset_id = s2cfg["cereal_check"]["asset_id"]
    cereal_2021 = _get_cereal_mask_2021(cfg["cereal_mask"])

    if not _asset_exists(asset_id) or overwrite:
        log.info("Building 2025 cereal behavior mask (per-pixel in EE)...")
        cereal_2025_computed, peak_ndvi, late_ndvi = build_cereal_mask_2025(
            project, s2cfg, cfg["cereal_mask"], aoi,
        )
        export_cereal_mask_asset(cereal_2025_computed, aoi, s2cfg, cfg["cereal_mask"], overwrite)

    cereal_2025_asset = load_cereal_mask_from_asset(asset_id)

    # Download viewing-only GeoTIFF (non-blocking)
    download_cereal_check_tif(cereal_2025_asset, aoi, s2cfg, overwrite)

    # Per-district stats — re-AND asset with cereal_2021 for exact counts
    if not dest_check.exists() or overwrite:
        check_df = compute_cereal_check_stats(cereal_2021, cereal_2025_asset, district_fc, cfg["cereal_mask"])
        dest_check.parent.mkdir(parents=True, exist_ok=True)
        check_df.to_csv(dest_check, index=False)
        log.info("Cereal check stats:")
        for _, row in check_df.iterrows():
            log.info("  %s: %d/%d pixels kept (%.0f%%)",
                     row["district"], row["cereal_pixels_2025"],
                     row["cereal_pixels_2021"], row["kept_share"] * 100)
        prov_kept = check_df["cereal_pixels_2025"].sum()
        prov_total = check_df["cereal_pixels_2021"].sum()
        log.info("Province total: %d/%d pixels kept (%.0f%%)",
                 prov_kept, prov_total,
                 100 * prov_kept / prov_total if prov_total > 0 else 0)
    else:
        log.info("Cereal check CSV exists: %s", dest_check)

    # --- Step 2: Server-side per-date NDVI/EVI batch export ---
    # Re-AND asset with cereal_2021 to eliminate border leak
    cereal_mask = cereal_2025_asset.And(cereal_2021).selfMask()

    table_asset_id = s2cfg["ndvi_table_asset"]

    if _asset_exists(table_asset_id) and not overwrite:
        log.info("NDVI table asset exists: %s — downloading...", table_asset_id)
    else:
        s2 = _get_s2_collection(s2cfg, aoi)
        n_dates = s2.aggregate_array("system:time_start").map(
            lambda t: ee.Date(t).format("YYYY-MM-dd")
        ).distinct().size().getInfo()
        log.info("Building server-side reduction for %d S2 dates...", n_dates)

        result_fc = _build_server_side_fc(s2, s2cfg, cereal_mask, district_fc, scale)

        task = export_ndvi_table_asset(result_fc, table_asset_id, overwrite)
        if task is not None:
            _poll_task(task, interval=60)

        manifest.record_asset(
            table_asset_id,
            source="Sentinel-2 NDVI/EVI per district (server-side batch export)",
            note=(
                "Produced with v2 cereal mask re-ANDed with cereal_2021. "
                f"Cloud Score+ >= {s2cfg['cloud_score_threshold']}, SCL snow masked. "
                f"reduceRegions at {scale} m."
            ),
            cereal_mask_asset=asset_id,
            reduce_scale_m=scale,
        )

    # Download table asset as CSV
    raw_csv = project_path("data/raw/sentinel2") / "sivas_s2_ndvi_district_v2.csv"
    download_table_asset_csv(table_asset_id, raw_csv)

    manifest.record(
        raw_csv,
        source="Downloaded from EE table asset",
        note=f"Local copy of {table_asset_id}",
    )

    # --- Post-process ---
    df = pd.read_csv(raw_csv)
    log.info("Raw export: %d rows", len(df))

    # Drop the .geo column if EE included it
    if ".geo" in df.columns:
        df = df.drop(columns=[".geo"])
    if "system:index" in df.columns:
        df = df.drop(columns=["system:index"])

    # Drop rows where NDVI is null (no clear pixels)
    df = df.dropna(subset=["ndvi_mean"])

    # Report dates surviving at two thresholds
    for threshold in [0.10, 0.30]:
        surviving = df[df["clear_share"] >= threshold]
        n_dates_surv = surviving.groupby("district")["date"].nunique()
        log.info("Dates per district surviving clear_share >= %.2f:", threshold)
        for dist, count in n_dates_surv.items():
            log.info("  %s: %d dates", dist, count)
        log.info("  Median: %.0f dates", n_dates_surv.median() if len(n_dates_surv) > 0 else 0)

    # Apply configured min_clear_share filter
    min_share = s2cfg["min_clear_share"]
    n_before = len(df)
    df = df[df["clear_share"] >= min_share].copy()
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        log.info("Dropped %d rows with clear_share < %.2f (%.1f%%)",
                 n_dropped, min_share, 100 * n_dropped / n_before)

    df = df.sort_values(["district", "date"]).reset_index(drop=True)

    dest_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest_csv, index=False)
    log.info("Wrote %s — %d rows, %d districts, %d unique dates",
             dest_csv.name, len(df), df["district"].nunique(), df["date"].nunique())

    return {"ndvi_csv": dest_csv, "cereal_check": dest_check}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run(args.project, args.overwrite)