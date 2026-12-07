"""Load config/config.yaml and resolve paths relative to the project root."""
from __future__ import annotations

import calendar
import os
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def get_ee_project() -> str | None:
    """Return the Earth Engine project ID.

    Reads from (in order):
      1. ``EE_PROJECT`` environment variable
      2. ``.ee_project`` file in the project root (git-ignored)

    Returns ``None`` if neither is set.
    """
    proj = os.environ.get("EE_PROJECT")
    if proj:
        return proj.strip()
    p = PROJECT_ROOT / ".ee_project"
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return None


def _deep_replace(obj, old: str, new: str):
    """Recursively replace *old* with *new* in all strings inside a config tree."""
    if isinstance(obj, str):
        return obj.replace(old, new)
    if isinstance(obj, dict):
        return {k: _deep_replace(v, old, new) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_replace(v, old, new) for v in obj]
    return obj


@lru_cache(maxsize=1)
def load_config(path: str | Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Resolve {EE_PROJECT} placeholders in asset IDs etc.
    ee_proj = get_ee_project()
    if ee_proj:
        cfg = _deep_replace(cfg, "{EE_PROJECT}", ee_proj)
    return cfg


def project_path(relative: str | Path) -> Path:
    """Turn a path from the config into an absolute path inside the project."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


# ------------------------------------------------------------------
# Season-aware configuration
# ------------------------------------------------------------------

def _pilot_hours(year: int) -> int:
    """Expected hourly time steps for Feb–Jun of *year* (handles leap years)."""
    return sum(calendar.monthrange(year, m)[1] for m in range(2, 7)) * 24


def season_config(year: int) -> dict:
    """Compute all season-specific dates and paths from the spring year.

    *year* is the calendar year of the spring frost season (e.g. 2025
    or 2016).  For backward compatibility the 2025 season maps to the
    original directory layout; other years get year-suffixed directories.
    """
    # Paths: 2025 keeps existing layout, other years get suffixed dirs
    is_default = (year == 2025)

    return {
        # --- Date windows (UTC, start-inclusive, end-exclusive) ---
        "pilot_start": f"{year}-02-01T00:00:00",
        "pilot_end": f"{year}-07-01T00:00:00",
        "preseason_start": f"{year - 1}-09-01T00:00:00",
        "preseason_end": f"{year}-02-01T00:00:00",
        "gdd_start": f"{year}-01-01",
        "jan1": f"{year}-01-01",

        # --- Data directories ---
        "raw_dir": "data/raw/era5_land" if is_default else f"data/raw/era5_land_{year}",
        "preseason_raw_dir": (
            "data/raw/era5_land_preseason" if is_default
            else f"data/raw/era5_land_preseason_{year}"
        ),
        "snow_raw_dir": (
            "data/raw/era5_land_snow" if is_default
            else f"data/raw/era5_land_snow_{year}"
        ),
        "interim_file": f"data/interim/era5land_sivas_{year}_hourly.nc",
        "processed_dir": "data/processed" if is_default else f"data/processed/{year}",
        "figures_dir": "outputs/figures" if is_default else f"outputs/figures/{year}",
        "metrics_dir": "outputs/metrics" if is_default else f"outputs/metrics/{year}",

        # --- Sentinel-2 date range ---
        "sentinel2_start": f"{year - 1}-09-01",
        "sentinel2_end": f"{year}-09-01",

        # --- Validation ---
        "expected_pilot_hours": _pilot_hours(year),
    }
