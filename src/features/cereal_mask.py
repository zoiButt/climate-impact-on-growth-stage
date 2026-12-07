"""Phase 6: WorldCereal 2021 winter-cereals mask → cereal fraction per ERA5 cell and district.

Downloads the wintercereals product from Earth Engine, computes cereal fraction
per ERA5 cell (using cell∩province intersection at native 10 m scale) and per
district (direct EE reduction over district polygons), and adds cereal columns
to frost_events.csv.

Produces:
  data/external/sivas_worldcereal_2021_wintercereals_100m.tif  (viewing only)
  data/processed/cereal_cells.nc
  data/processed/district_cereal_area.csv
  data/processed/frost_events.csv  (cereal columns added)

Run:  python -m src.features.cereal_mask --project YOUR_GCP_PROJECT_ID [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box, mapping

from src.acquisition import manifest
from src.config.settings import load_config, project_path
from src.preprocessing.grid_districts import load_boundaries

log = logging.getLogger(__name__)

EQUAL_AREA_CRS = "EPSG:6933"


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _get_wc_image(cfg: dict) -> ee.Image:
    """Mosaic wintercereals classification images covering Sivas."""
    coll = ee.ImageCollection(cfg["ee_collection"])
    wc = coll.filter(ee.Filter.eq("product", cfg["product"]))
    return wc.select(cfg["band"]).mosaic()


def _cell_province_intersection(
    lat: float, lon: float, half_lat: float, half_lon: float,
    province_geom,
) -> dict | None:
    """Return GeoJSON of cell∩province, or None if empty."""
    cell = box(lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat)
    inter = cell.intersection(province_geom)
    if inter.is_empty:
        return None
    return mapping(inter)


def _area_km2_6933(geojson: dict) -> float:
    """Compute area in km² using EPSG:6933 (World Cylindrical Equal Area)."""
    gdf = gpd.GeoDataFrame(geometry=[gpd.GeoSeries.from_wkt(
        [__import__("shapely").geometry.shape(geojson).wkt]
    )[0]], crs="EPSG:4326")
    return float(gdf.to_crs(EQUAL_AREA_CRS).geometry.area.iloc[0] / 1e6)


# ------------------------------------------------------------------
# Step 1: Download reference raster (100 m, viewing only)
# ------------------------------------------------------------------

def download_reference_tif(project: str, cfg: dict, overwrite: bool = False) -> Path:
    dest = project_path(cfg["reference_tif"])
    if dest.exists() and not overwrite:
        log.info("Reference TIF exists: %s", dest)
        return dest

    ee.Initialize(project=project)
    img = _get_wc_image(cfg)

    aoi_cfg = load_config()["aoi"]
    bounds = [35.75, 38.35, 38.15, 40.75]  # Sivas bounding box from grid
    region = ee.Geometry.Rectangle(bounds)

    url = img.clip(region).getDownloadURL({
        "scale": cfg["reference_scale"],
        "region": region,
        "format": "GEO_TIFF",
        "crs": "EPSG:4326",
    })

    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tif.part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)

    # Inspect
    import rasterio
    with rasterio.open(dest) as src:
        data = src.read(1)
        log.info("Reference TIF: CRS=%s, shape=%s, res=%s, bounds=%s",
                 src.crs, src.shape, src.res, src.bounds)
        log.info("  Nodata=%s, dtype=%s", src.nodata, src.dtypes)
        unique, counts = np.unique(data[data != src.nodata] if src.nodata is not None else data,
                                    return_counts=True)
        for v, c in zip(unique, counts):
            log.info("  Value %s: %d pixels (%.1f%%)", v, c, 100 * c / data.size)

        # Identify product from tags
        tags = src.tags()
        log.info("  Tags: %s", tags)

    manifest.record(
        dest,
        source=f"WorldCereal 2021 wintercereals (EE {cfg['ee_collection']})",
        product=cfg["product"],
        scale_m=cfg["reference_scale"],
        note="100 m reference raster for viewing only, NOT for area calculations",
    )
    log.info("Wrote %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


# ------------------------------------------------------------------
# Step 2: Per-cell cereal fraction via EE reduceRegions at native 10 m
# ------------------------------------------------------------------

def compute_cell_fractions(
    project: str, cfg: dict, overwrite: bool = False,
) -> Path:
    dest = project_path(cfg["output_cells"])
    if dest.exists() and not overwrite:
        log.info("cereal_cells.nc exists: %s", dest)
        return dest

    ee.Initialize(project=project)
    img = _get_wc_image(cfg)
    # WorldCereal MODELS only classifies cropland pixels; non-cropland is nodata.
    # To get cereal fraction of TOTAL land, we need:
    #   cereal_count (pixels == cereal_value) / total_pixel_count (all land pixels)
    # We use a two-band image: band 0 = cereal (0/1), band 1 = constant 1 (for total count)
    cereal_binary = img.eq(cfg["cereal_value"]).unmask(0)  # 1 where cereal, 0 everywhere else
    total_ref = ee.Image(1)  # always 1, for counting total pixels
    two_band = cereal_binary.rename("cereal").addBands(total_ref.rename("total"))

    # Load ERA5 grid and province
    interim = xr.open_dataset(project_path(load_config()["preprocessing"]["output_file"]))
    lats = interim["latitude"].values
    lons = interim["longitude"].values
    in_prov = interim["in_province"].values.astype(bool)
    interim.close()

    province_gdf, _ = load_boundaries()
    province_geom = province_gdf.to_crs("EPSG:4326").geometry.union_all()

    lat_res = abs(float(np.diff(lats).mean())) if len(lats) > 1 else 0.1
    lon_res = abs(float(np.diff(lons).mean())) if len(lons) > 1 else 0.1
    half_lat = lat_res / 2.0
    half_lon = lon_res / 2.0

    # Build features for province cells only
    features = []
    cell_meta = {}  # (i, j) -> intersection GeoJSON + area_km2
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            if not in_prov[i, j]:
                continue
            inter_geojson = _cell_province_intersection(
                float(lat), float(lon), half_lat, half_lon, province_geom
            )
            if inter_geojson is None:
                continue
            area_km2 = _area_km2_6933(inter_geojson)
            cell_meta[(i, j)] = {"geojson": inter_geojson, "area_km2": area_km2}
            feat = ee.Feature(ee.Geometry(inter_geojson), {"row": i, "col": j})
            features.append(feat)

    log.info("Built %d cell∩province features for reduceRegions", len(features))

    # reduceRegions at native CRS (no scale override — uses native pixel grid)
    fc = ee.FeatureCollection(features)
    coll = ee.ImageCollection(cfg["ee_collection"])
    wc_coll = coll.filter(ee.Filter.eq("product", cfg["product"]))
    proj = wc_coll.first().select(cfg["band"]).projection()

    reduced = two_band.reduceRegions(
        collection=fc,
        reducer=ee.Reducer.sum().forEachBand(two_band),
        crs=proj,
        tileScale=4,
    )
    results = reduced.getInfo()

    # Parse results into arrays
    n_lat, n_lon = len(lats), len(lons)
    cereal_frac = np.zeros((n_lat, n_lon), dtype=np.float64)
    cereal_area = np.zeros((n_lat, n_lon), dtype=np.float64)
    cereal_pixels = np.zeros((n_lat, n_lon), dtype=np.int32)
    total_pixels = np.zeros((n_lat, n_lon), dtype=np.int32)

    for feat in results["features"]:
        props = feat["properties"]
        i, j = props["row"], props["col"]
        cereal_sum = props.get("cereal", 0) or 0  # sum of 0/1 = count of cereal pixels
        total_sum = props.get("total", 0) or 0    # sum of 1s = total pixels in region

        cereal_pixels[i, j] = int(cereal_sum)
        total_pixels[i, j] = int(total_sum)

        if total_sum > 0:
            cereal_frac[i, j] = cereal_sum / total_sum  # fraction of TOTAL land
        meta = cell_meta.get((i, j))
        if meta:
            cereal_area[i, j] = cereal_frac[i, j] * meta["area_km2"]

    # Save as NetCDF
    ds = xr.Dataset(
        {
            "cereal_fraction": (["latitude", "longitude"], cereal_frac,
                                {"units": "1", "long_name": "Winter cereal fraction of total land (WorldCereal 2021)",
                                 "note": "cereal_pixels / total_pixels at native ~10 m scale over cell∩province"}),
            "cereal_area_km2": (["latitude", "longitude"], cereal_area,
                                {"units": "km2", "long_name": "Winter cereal area in cell∩province",
                                 "area_crs": EQUAL_AREA_CRS}),
            "cereal_pixel_count": (["latitude", "longitude"], cereal_pixels,
                                   {"long_name": "Pixels classified as winter cereal (value 100) in cell∩province"}),
            "total_pixel_count": (["latitude", "longitude"], total_pixels,
                                  {"long_name": "Total pixels in cell∩province (from ee.Image(1))"}),
        },
        coords={"latitude": lats, "longitude": lons},
        attrs={
            "source": f"WorldCereal 2021 wintercereals ({cfg['ee_collection']})",
            "classification_band_values": "0 = other (not target crop), 100 = winter cereal. "
                "EE catalog: 'Typically we'd want to mask the other class (value 0) in the images.' "
                "Nodata (masked) pixels occur where the WorldCereal mosaic has no coverage. "
                "Our cereal_binary = img.eq(100).unmask(0) treats both value-0 and nodata as not-cereal, "
                "so cereal_fraction = cereal_pixels / total_pixels is correct either way.",
            "area_projection": EQUAL_AREA_CRS,
            "limitation": cfg["limitation"],
        },
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp)
    tmp.rename(dest)
    log.info("Wrote %s — province cereal area: %.1f km²",
             dest.name, float(cereal_area.sum()))
    return dest


# ------------------------------------------------------------------
# Step 3: Per-district cereal area via EE reduceRegions
# ------------------------------------------------------------------

def compute_district_cereal(
    project: str, cfg: dict, overwrite: bool = False,
) -> Path:
    dest = project_path(cfg["output_district"])
    if dest.exists() and not overwrite:
        log.info("district_cereal_area.csv exists: %s", dest)
        return dest

    ee.Initialize(project=project)
    img = _get_wc_image(cfg)
    # Same approach as cell fractions: unmask nodata to 0, count cereal vs total
    cereal_binary = img.eq(cfg["cereal_value"]).unmask(0)
    total_ref = ee.Image(1)
    two_band = cereal_binary.rename("cereal").addBands(total_ref.rename("total"))

    _, districts_gdf = load_boundaries()
    districts_gdf = districts_gdf.to_crs("EPSG:4326")

    # Build ee features from district polygons
    features = []
    district_areas_km2 = {}
    for _, row in districts_gdf.iterrows():
        name = row["district"]
        geojson = mapping(row.geometry)
        feat = ee.Feature(ee.Geometry(geojson), {"district": name})
        features.append(feat)
        gdf_tmp = gpd.GeoDataFrame(geometry=[row.geometry], crs="EPSG:4326")
        district_areas_km2[name] = float(gdf_tmp.to_crs(EQUAL_AREA_CRS).geometry.area.iloc[0] / 1e6)

    fc = ee.FeatureCollection(features)
    coll = ee.ImageCollection(cfg["ee_collection"])
    proj = coll.filter(ee.Filter.eq("product", cfg["product"])).first().select(cfg["band"]).projection()
    reduced = two_band.reduceRegions(
        collection=fc,
        reducer=ee.Reducer.sum().forEachBand(two_band),
        crs=proj,
        tileScale=4,
    )
    results = reduced.getInfo()

    rows = []
    for feat in results["features"]:
        props = feat["properties"]
        name = props["district"]
        cereal_sum = props.get("cereal", 0) or 0
        total_sum = props.get("total", 0) or 0
        d_area = district_areas_km2[name]
        cereal_share = cereal_sum / total_sum if total_sum > 0 else 0.0
        cereal_km2 = cereal_share * d_area
        rows.append({
            "district": name,
            "district_area_km2": round(d_area, 1),
            "cereal_area_km2": round(cereal_km2, 1),
            "cereal_share": round(cereal_share, 4),
            "cereal_pixels": int(cereal_sum),
            "total_pixels": int(total_sum),
        })

    df = pd.DataFrame(rows).sort_values("district").reset_index(drop=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)

    total_cereal = df["cereal_area_km2"].sum()
    total_area = df["district_area_km2"].sum()
    log.info("Wrote %s — %d districts", dest.name, len(df))
    log.info("Total cereal area: %.1f km² (%.1f%% of %.0f km² province)",
             total_cereal, 100 * total_cereal / total_area, total_area)

    # Top/bottom 5
    top5 = df.nlargest(5, "cereal_share")
    bot5 = df.nsmallest(5, "cereal_share")
    log.info("Top 5 cereal share:\n%s", top5[["district", "cereal_share", "cereal_area_km2"]].to_string(index=False))
    log.info("Bottom 5 cereal share:\n%s", bot5[["district", "cereal_share", "cereal_area_km2"]].to_string(index=False))

    return dest


# ------------------------------------------------------------------
# Step 4: Add cereal columns to frost_events.csv
# ------------------------------------------------------------------

def add_cereal_to_frost_events(cfg: dict) -> Path:
    frost_path = project_path(load_config()["frost_detection"]["output_dir"]) / "frost_events.csv"
    if not frost_path.exists():
        log.warning("frost_events.csv not found, skipping cereal join")
        return frost_path

    cereal_ds = xr.open_dataset(project_path(cfg["output_cells"]))
    lats = cereal_ds["latitude"].values
    lons = cereal_ds["longitude"].values
    cereal_frac = cereal_ds["cereal_fraction"].values
    cereal_area = cereal_ds["cereal_area_km2"].values
    cereal_ds.close()

    # Build lookup: (row, col) -> (frac, area)
    lat_to_row = {round(float(lats[i]), 4): i for i in range(len(lats))}
    lon_to_col = {round(float(lons[j]), 4): j for j in range(len(lons))}

    df = pd.read_csv(frost_path)

    # Drop existing cereal columns (idempotent)
    for col in ["cereal_fraction", "cereal_area_km2", "cell_row", "cell_col"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Map lat/lon to integer cell indices
    df["cell_row"] = df["lat"].round(4).map(lat_to_row)
    df["cell_col"] = df["lon"].round(4).map(lon_to_col)

    # Assert 100% match
    unmatched = df["cell_row"].isna().sum() + df["cell_col"].isna().sum()
    assert unmatched == 0, f"{unmatched} frost event rows failed cell index lookup"

    df["cell_row"] = df["cell_row"].astype(int)
    df["cell_col"] = df["cell_col"].astype(int)

    # Join cereal values by integer index
    df["cereal_fraction"] = df.apply(
        lambda r: float(cereal_frac[r["cell_row"], r["cell_col"]]), axis=1
    )
    df["cereal_area_km2"] = df.apply(
        lambda r: float(cereal_area[r["cell_row"], r["cell_col"]]), axis=1
    )

    df.to_csv(frost_path, index=False)
    log.info("Added cereal columns to frost_events.csv (%d rows, 0 unmatched)", len(df))
    return frost_path


# ------------------------------------------------------------------
# Map
# ------------------------------------------------------------------

def plot_cereal_map(cfg: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    cereal_ds = xr.open_dataset(project_path(cfg["output_cells"]))
    interim = xr.open_dataset(project_path(load_config()["preprocessing"]["output_file"]))
    in_prov = interim["in_province"].values.astype(bool)
    interim.close()

    lats = cereal_ds["latitude"].values
    lons = cereal_ds["longitude"].values
    frac = cereal_ds["cereal_fraction"].values.copy()
    cereal_ds.close()

    province_gdf, districts_gdf = load_boundaries()

    lat_res = abs(float(np.diff(lats).mean()))
    lon_res = abs(float(np.diff(lons).mean()))

    fig, ax = plt.subplots(figsize=(10, 8))

    # Draw cells
    norm = Normalize(vmin=0, vmax=0.5)
    cmap = plt.cm.YlGn

    for i in range(len(lats)):
        for j in range(len(lons)):
            x0 = lons[j] - lon_res / 2
            y0 = lats[i] - lat_res / 2
            if in_prov[i, j]:
                color = cmap(norm(frac[i, j]))
                rect = plt.Rectangle((x0, y0), lon_res, lat_res,
                                     facecolor=color, edgecolor="grey",
                                     linewidth=0.3, alpha=0.9)
            else:
                rect = plt.Rectangle((x0, y0), lon_res, lat_res,
                                     facecolor="#e0e0e0", edgecolor="grey",
                                     linewidth=0.1, alpha=0.4)
            ax.add_patch(rect)

    # District borders
    districts_gdf.boundary.plot(ax=ax, color="black", linewidth=0.5)
    # Province outline bold
    province_gdf.boundary.plot(ax=ax, color="black", linewidth=2)

    ax.set_xlim(lons[0] - lon_res, lons[-1] + lon_res)
    ax.set_ylim(lats[-1] - lat_res, lats[0] + lat_res)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Winter cereal fraction per ERA5-Land cell (WorldCereal 2021)")
    ax.set_aspect("equal")

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="Cereal fraction", shrink=0.7)

    out = project_path("outputs/figures") / "cereal_fraction_map.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close()
    log.info("Saved %s", out)
    return out


# ------------------------------------------------------------------
# Orchestrator
# ------------------------------------------------------------------

def run(project: str, overwrite: bool = False) -> None:
    cfg = load_config()["cereal_mask"]

    download_reference_tif(project, cfg, overwrite)
    compute_cell_fractions(project, cfg, overwrite)
    compute_district_cereal(project, cfg, overwrite)
    add_cereal_to_frost_events(cfg)
    plot_cereal_map(cfg)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run(args.project, args.overwrite)
