"""Phase 1: download, filter and verify the Sivas province + district boundaries.

Run:  python -m src.acquisition.boundaries
"""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import geopandas as gpd

from src.acquisition import manifest
from src.config.settings import load_config, project_path

log = logging.getLogger(__name__)
EQUAL_AREA = "EPSG:6933"


def _download(url: str, dest: Path) -> Path:
    if dest.exists():
        log.info("Using cached %s", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s", url)
    urllib.request.urlretrieve(url, dest)
    head = dest.read_bytes()[:200]
    if b"git-lfs" in head:  # GitHub served the LFS pointer instead of the file
        dest.unlink()
        raise RuntimeError(f"Got a Git LFS pointer, not data, from {url}")
    return dest


def select_province(adm1: gpd.GeoDataFrame, name: str) -> gpd.GeoDataFrame:
    hit = adm1[adm1["shapeName"].str.casefold() == name.casefold()]
    if len(hit) != 1:
        raise ValueError(f"Expected 1 province named {name!r}, found {len(hit)}")
    return hit[["shapeName", "shapeID", "geometry"]].reset_index(drop=True)


def select_districts(adm2: gpd.GeoDataFrame, province: gpd.GeoDataFrame,
                     min_overlap: float = 0.5) -> gpd.GeoDataFrame:
    """Districts whose area lies mostly (>min_overlap) inside the province polygon."""
    a2 = adm2.to_crs(EQUAL_AREA)
    prov = province.to_crs(EQUAL_AREA).geometry.iloc[0]
    share = a2.geometry.intersection(prov).area / a2.geometry.area
    out = adm2[share > min_overlap].copy()
    out["district"] = out["shapeName"].replace({"Sivas merkez": "Merkez"})
    out["area_km2"] = out.to_crs(EQUAL_AREA).area / 1e6
    return out[["district", "shapeName", "shapeID", "area_km2", "geometry"]].sort_values("district").reset_index(drop=True)


def verify(province: gpd.GeoDataFrame, districts: gpd.GeoDataFrame, expected: int) -> dict:
    prov_area = province.to_crs(EQUAL_AREA).area.iloc[0] / 1e6
    union_area = districts.to_crs(EQUAL_AREA).union_all().area / 1e6
    report = {
        "district_count": len(districts),
        "expected_district_count": expected,
        "province_area_km2": round(float(prov_area), 1),
        "district_union_area_km2": round(float(union_area), 1),
        "coverage_ratio": round(float(union_area / prov_area), 4),
        "bounds_lon_lat": [round(float(v), 4) for v in province.total_bounds],
    }
    if len(districts) != expected:
        raise ValueError(f"District count {len(districts)} != expected {expected}: {sorted(districts.district)}")
    if not 0.98 <= report["coverage_ratio"] <= 1.02:
        raise ValueError(f"Districts cover {report['coverage_ratio']:.1%} of the province")
    return report


def run() -> dict:
    cfg = load_config()["aoi"]
    ext = project_path(load_config()["paths"]["external"])
    adm1 = gpd.read_file(_download(cfg["boundaries"]["adm1_url"], ext / "geoBoundaries-TUR-ADM1.geojson"))
    adm2 = gpd.read_file(_download(cfg["boundaries"]["adm2_url"], ext / "geoBoundaries-TUR-ADM2.geojson"))

    province = select_province(adm1, cfg["province_name"])
    districts = select_districts(adm2, province)
    report = verify(province, districts, cfg["expected_district_count"])

    pf, df = project_path(cfg["boundaries"]["province_file"]), project_path(cfg["boundaries"]["districts_file"])
    province.to_file(pf, driver="GeoJSON")
    districts.to_file(df, driver="GeoJSON")
    for f in (pf, df):
        manifest.record(f, source=cfg["boundaries"]["source"], derived_from=[cfg["boundaries"]["adm1_url"], cfg["boundaries"]["adm2_url"]], **report)
    log.info("Boundaries OK: %s", report)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()
