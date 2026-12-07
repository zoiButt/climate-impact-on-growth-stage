"""Append-only data manifest: every download gets one JSON line with its provenance."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config.settings import load_config, project_path


def sha256(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def record_asset(asset_id: str, source: str, **details) -> dict:
    """Write a manifest entry for an Earth Engine asset (no local file)."""
    entry = {
        "asset_id": asset_id,
        "source": source,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **details,
    }
    manifest = project_path(load_config()["paths"]["manifest"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    return entry


def record(file: Path, source: str, **details) -> dict:
    """Write a manifest entry for `file` and return it."""
    file = Path(file)
    entry = {
        "file": str(file.relative_to(project_path("."))) if file.is_absolute() else str(file),
        "source": source,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "size_bytes": file.stat().st_size,
        "sha256": sha256(file),
        **details,
    }
    manifest = project_path(load_config()["paths"]["manifest"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    return entry
