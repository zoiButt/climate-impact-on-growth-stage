"""Phase 11: fetch forecast, archive, and hindcast data from Open-Meteo.

Open-Meteo provides free weather data (10k calls/day, no API key):
  - Forecast API: current forecast for the next 5+ days
  - Archive API: ERA5 reanalysis (0.25°) for gap-filling GDD
  - Previous Runs API: archived forecasts at specific lead times (1–7 days)
    for true hindcast testing (temperature, dew point, wind)
  - Historical Forecast API: stitched best-available runs (includes snow_depth)

Reliability: retries with exponential backoff, batch-to-disk caching,
resume from saved batches on restart.

Only province cells (in_province == True, ~362 cells) are requested,
not the full 768-cell grid.

Each fetch writes a manifest entry via manifest.record().

Run via the orchestrator:  python -m src.forecast.run_forecast
"""
from __future__ import annotations

import json
import logging
import time as time_mod
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from src.acquisition import manifest
from src.config.settings import load_config, project_path

log = logging.getLogger(__name__)

# Open-Meteo hourly variable names (not ERA5-Land names)
HOURLY_VARS = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "snow_depth"]

# Retry settings
MAX_RETRIES = 5
INITIAL_BACKOFF_S = 2.0    # first retry waits 2s, then 4s, 8s, 16s, 32s


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _build_url(endpoint: str, lats: list[float], lons: list[float],
               hourly_vars: list[str], extra_params: dict | None = None) -> str:
    """Build an Open-Meteo API URL for one or more points.

    Parameters
    ----------
    endpoint : base URL (e.g. https://api.open-meteo.com/v1/forecast)
    lats, lons : coordinate lists (same length)
    hourly_vars : Open-Meteo variable names
    extra_params : additional query parameters (start_date, end_date, etc.)

    Returns
    -------
    Full URL string with query parameters.
    """
    params = {
        "latitude": ",".join(f"{lat:.4f}" for lat in lats),
        "longitude": ",".join(f"{lon:.4f}" for lon in lons),
        "hourly": ",".join(hourly_vars),
        "timezone": "UTC",
    }
    if extra_params:
        params.update(extra_params)

    query = "&".join(f"{k}={v}" for k, v in params.items())
    return f"{endpoint}?{query}"


def _request_with_retry(url: str, max_retries: int = MAX_RETRIES,
                        initial_backoff: float = INITIAL_BACKOFF_S) -> dict:
    """GET request with exponential backoff on failure.

    Retries on timeout, connection errors, and 5xx server errors.
    Raises on 4xx client errors (no point retrying).
    """
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=90)
            if resp.status_code < 500:
                resp.raise_for_status()
                return resp.json()
            # 5xx — retryable
            log.warning("Server error %d on attempt %d/%d, retrying...",
                        resp.status_code, attempt + 1, max_retries)
        except (requests.Timeout, requests.ConnectionError) as e:
            log.warning("Request failed on attempt %d/%d: %s",
                        attempt + 1, max_retries, e)

        if attempt < max_retries - 1:
            wait = initial_backoff * (2 ** attempt)
            log.info("Waiting %.1f s before retry...", wait)
            time_mod.sleep(wait)

    raise requests.ConnectionError(
        f"All {max_retries} attempts failed for URL (first 200 chars): {url[:200]}"
    )


def _batch_cache_path(cache_dir: Path, batch_idx: int) -> Path:
    """Path for a cached batch file."""
    return cache_dir / f"batch_{batch_idx:04d}.json"


def _save_batch(cache_dir: Path, batch_idx: int,
                batch_lats: list[float], batch_lons: list[float],
                items: list[dict], hourly_vars: list[str]) -> dict:
    """Save a batch result to disk and return parsed (coord → DataFrame) dict."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _batch_cache_path(cache_dir, batch_idx)

    # Save raw JSON for resume
    cache_path.write_text(json.dumps({
        "lats": batch_lats,
        "lons": batch_lons,
        "items": items,
        "hourly_vars": hourly_vars,
    }), encoding="utf-8")

    return _parse_items(items, batch_lats, batch_lons, hourly_vars)


def _load_batch(cache_dir: Path, batch_idx: int) -> dict | None:
    """Load a cached batch from disk if it exists. Returns parsed dict or None."""
    cache_path = _batch_cache_path(cache_dir, batch_idx)
    if not cache_path.exists():
        return None

    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    return _parse_items(raw["items"], raw["lats"], raw["lons"], raw["hourly_vars"])


def _parse_items(items: list[dict], batch_lats: list[float],
                 batch_lons: list[float], hourly_vars: list[str]) -> dict:
    """Parse Open-Meteo JSON items into {(lat, lon): DataFrame}."""
    result = {}
    for i, item in enumerate(items):
        if "error" in item:
            log.warning("API error for point (%.4f, %.4f): %s",
                        batch_lats[i], batch_lons[i],
                        item.get("reason", item["error"]))
            continue

        hourly = item.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            continue

        df = pd.DataFrame({"time": pd.to_datetime(times)})
        for var in hourly_vars:
            df[var] = hourly.get(var, [None] * len(times))

        coord = (round(batch_lats[i], 4), round(batch_lons[i], 4))
        result[coord] = df
    return result


def _batch_request(
    endpoint: str,
    lats: np.ndarray,
    lons: np.ndarray,
    hourly_vars: list[str],
    extra_params: dict | None,
    batch_size: int,
    pause: float,
    cache_dir: Path | None = None,
) -> dict[tuple[float, float], pd.DataFrame]:
    """Fetch data for all grid points in batches with retry and disk caching.

    Parameters
    ----------
    cache_dir : if provided, each batch is saved to disk and loaded on resume.
        A batch that already exists on disk is skipped (not re-fetched).

    Returns dict mapping (lat, lon) → DataFrame.
    """
    result = {}
    n_points = len(lats)
    n_batches = (n_points + batch_size - 1) // batch_size

    for b in range(n_batches):
        # Try loading from cache first
        if cache_dir is not None:
            cached = _load_batch(cache_dir, b)
            if cached is not None:
                result.update(cached)
                log.info("Batch %d/%d: loaded from cache (%d points)",
                         b + 1, n_batches, len(cached))
                continue

        start = b * batch_size
        end = min(start + batch_size, n_points)
        batch_lats = lats[start:end].tolist()
        batch_lons = lons[start:end].tolist()

        url = _build_url(endpoint, batch_lats, batch_lons, hourly_vars, extra_params)
        log.info("Batch %d/%d: %d points (fetching)", b + 1, n_batches, len(batch_lats))

        data = _request_with_retry(url)

        # Single point returns a dict; multiple points returns a list
        items = data if isinstance(data, list) else [data]

        # Save to cache and parse
        if cache_dir is not None:
            parsed = _save_batch(cache_dir, b, batch_lats, batch_lons,
                                 items, hourly_vars)
        else:
            parsed = _parse_items(items, batch_lats, batch_lons, hourly_vars)

        result.update(parsed)

        if b < n_batches - 1:
            time_mod.sleep(pause)

    log.info("Fetched data for %d / %d points", len(result), n_points)
    return result


def _get_province_coords(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Get coordinates for province cells only (in_province == True).

    Returns (lats_1d, lons_1d) — only the ~362 cells inside the province,
    not the full 768-cell bounding box.
    """
    interim_path = project_path(cfg["preprocessing"]["output_file"])
    if not interim_path.exists():
        raise FileNotFoundError(
            f"Reference interim file not found: {interim_path}. "
            "Run preprocessing first (python -m src.preprocessing.era5_preprocess)."
        )
    ds = xr.open_dataset(interim_path)
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    in_prov = ds["in_province"].values.astype(bool)  # (lat, lon)
    ds.close()

    # Extract only province cells
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    prov_lats = lat_grid[in_prov].ravel()
    prov_lons = lon_grid[in_prov].ravel()

    log.info("Province cells: %d (of %d total grid cells)",
             len(prov_lats), lat_grid.size)
    return prov_lats, prov_lons


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def fetch_forecast(cfg: dict) -> dict[tuple[float, float], pd.DataFrame]:
    """Fetch current forecast for province cells.

    Returns dict mapping (lat, lon) → DataFrame with hourly forecast data.
    Writes a manifest entry.
    """
    fcfg = cfg["forecast"]
    endpoint = fcfg["endpoints"]["forecast"]
    batch_size = fcfg["batch_size"]
    pause = fcfg["pause_seconds"]
    fetch_days = fcfg["fetch_days"]

    lats, lons = _get_province_coords(cfg)

    extra_params = {
        "forecast_days": str(fetch_days),
        "models": fcfg["model"],
    }

    out_dir = project_path(fcfg["output_dir"])
    cache_dir = out_dir / "_cache_forecast"

    log.info("Fetching %d-day forecast for %d province cells from %s",
             fetch_days, len(lats), endpoint)
    result = _batch_request(endpoint, lats, lons, HOURLY_VARS,
                            extra_params, batch_size, pause,
                            cache_dir=cache_dir)

    # Write manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = out_dir / "forecast_manifest.json"
    manifest_file.write_text(f'{{"n_points": {len(result)}, "fetch_days": {fetch_days}}}')
    manifest.record(manifest_file, source=f"Open-Meteo forecast API ({fcfg['model']})",
                    n_points=len(result), fetch_days=fetch_days)

    return result


def fetch_archive(start_date: str, end_date: str,
                  cfg: dict) -> dict[tuple[float, float], pd.DataFrame]:
    """Fetch ERA5 reanalysis archive from Open-Meteo for GDD gap-filling.

    Parameters
    ----------
    start_date, end_date : ISO date strings (inclusive)
    cfg : project config

    Returns dict mapping (lat, lon) → DataFrame.
    """
    fcfg = cfg["forecast"]
    endpoint = fcfg["endpoints"]["archive"]
    batch_size = fcfg["batch_size"]
    pause = fcfg["pause_seconds"]

    lats, lons = _get_province_coords(cfg)

    extra_params = {
        "start_date": start_date,
        "end_date": end_date,
    }

    out_dir = project_path(fcfg["output_dir"])
    cache_dir = out_dir / f"_cache_archive_{start_date}_{end_date}"

    log.info("Fetching archive %s to %s for %d province cells",
             start_date, end_date, len(lats))
    result = _batch_request(endpoint, lats, lons,
                            ["temperature_2m"],  # only t2m needed for GDD
                            extra_params, batch_size, pause,
                            cache_dir=cache_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = out_dir / "archive_manifest.json"
    manifest_file.write_text(
        f'{{"n_points": {len(result)}, "start": "{start_date}", "end": "{end_date}"}}')
    manifest.record(manifest_file, source="Open-Meteo archive API (ERA5 0.25°)",
                    n_points=len(result), start_date=start_date, end_date=end_date)

    return result


def fetch_hindcast(lead_days: int, target_start: str, target_end: str,
                   cfg: dict) -> dict[tuple[float, float], pd.DataFrame]:
    """Fetch hindcast data using the Previous Runs API (true forecast test).

    Uses the Previous Runs API with _previous_dayN suffixes to retrieve
    what the forecast model predicted N days in advance. This gives a
    genuine forecast-skill test, unlike the Historical Forecast API which
    stitches the best short-range run for each time step.

    Snow depth is NOT available at lead times on the Previous Runs API
    (returns all nulls). Snow is fetched separately from the Historical
    Forecast API (stitched near-analysis) — see fetch_hindcast_snow().

    Parameters
    ----------
    lead_days : forecast lead time (1, 2, or 3)
    target_start, target_end : date range for the target window
    cfg : project config

    Returns dict mapping (lat, lon) → DataFrame with columns:
        time, temperature_2m, dew_point_2m, wind_speed_10m
        (no snow_depth — added separately by the orchestrator)
    """
    fcfg = cfg["forecast"]
    endpoint = fcfg["endpoints"]["previous_runs"]
    batch_size = fcfg["batch_size"]
    pause = fcfg["pause_seconds"]

    lats, lons = _get_province_coords(cfg)

    # Build variable names with _previous_dayN suffix
    suffix = f"_previous_day{lead_days}"
    met_vars = ["temperature_2m", "dew_point_2m", "wind_speed_10m"]
    lead_vars = [v + suffix for v in met_vars]

    extra_params = {
        "start_date": target_start,
        "end_date": target_end,
        "models": fcfg["model"],
    }

    out_dir = project_path(fcfg["hindcast_dir"])
    cache_dir = out_dir / f"_cache_previous_day{lead_days}"

    log.info("Fetching hindcast (Previous Runs, %d-day lead) %s to %s, %d province cells",
             lead_days, target_start, target_end, len(lats))
    result = _batch_request(endpoint, lats, lons, lead_vars,
                            extra_params, batch_size, pause,
                            cache_dir=cache_dir)

    # Rename columns: strip the _previous_dayN suffix for downstream consistency
    for coord, df in result.items():
        rename_map = {v + suffix: v for v in met_vars}
        result[coord] = df.rename(columns=rename_map)

    # Manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = out_dir / f"hindcast_lead{lead_days}d_manifest.json"
    manifest_file.write_text(json.dumps({
        "api": "Previous Runs",
        "lead_days": lead_days,
        "target": f"{target_start} to {target_end}",
        "n_points": len(result),
        "variables": met_vars,
        "note": "True forecast at specified lead time (not stitched near-analysis)",
    }))
    manifest.record(manifest_file,
                    source=f"Open-Meteo Previous Runs API ({fcfg['model']}, "
                           f"{lead_days}-day lead)",
                    lead_days=lead_days, n_points=len(result))

    return result


def fetch_hindcast_snow(target_start: str, target_end: str,
                        cfg: dict) -> dict[tuple[float, float], pd.DataFrame]:
    """Fetch snow depth from the Historical Forecast API (stitched near-analysis).

    Snow depth is not available at specific lead times on the Previous Runs API.
    This function fetches the stitched best-available snow_depth from the
    Historical Forecast API instead. This is NOT a true forecast test for snow —
    it is near-analysis (best short-range run for each time step).

    If snow depth is unavailable or all null, returns empty DataFrames with
    snow_depth = 0 (conservative: assumes no snow insulation → no risk reduction).

    Returns dict mapping (lat, lon) → DataFrame with columns: time, snow_depth.
    """
    fcfg = cfg["forecast"]
    endpoint = fcfg["endpoints"]["historical_forecast"]
    batch_size = fcfg["batch_size"]
    pause = fcfg["pause_seconds"]

    lats, lons = _get_province_coords(cfg)

    extra_params = {
        "start_date": target_start,
        "end_date": target_end,
        "models": fcfg["model"],
    }

    out_dir = project_path(fcfg["hindcast_dir"])
    cache_dir = out_dir / "_cache_snow_historical"

    log.info("Fetching snow depth (Historical Forecast, near-analysis) %s to %s, %d cells",
             target_start, target_end, len(lats))
    result = _batch_request(endpoint, lats, lons, ["snow_depth"],
                            extra_params, batch_size, pause,
                            cache_dir=cache_dir)

    # Manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = out_dir / "hindcast_snow_manifest.json"
    manifest_file.write_text(json.dumps({
        "api": "Historical Forecast (stitched)",
        "target": f"{target_start} to {target_end}",
        "n_points": len(result),
        "variables": ["snow_depth"],
        "note": "Near-analysis (stitched best short-range run), NOT a true "
                "forecast at a specific lead time. Snow depth is not available "
                "on the Previous Runs API.",
    }))
    manifest.record(manifest_file,
                    source="Open-Meteo Historical Forecast API (snow, near-analysis)",
                    n_points=len(result))

    return result
