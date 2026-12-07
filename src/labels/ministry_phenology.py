"""Parse Ministry of Agriculture monthly phenology xlsx files for Sivas.

Source: T.C. Tarim ve Orman Bakanligi, Iklim, Fenolojik Durum ve Sulama
Izleme Istatistikleri, Tablo-1 Il Duzeyi Fenolojik Gozlem Raporu.

Usage:
    python -m src.labels.ministry_phenology          # rebuild CSV from xlsx
    python -m src.labels.ministry_phenology --check   # print + validate only
"""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

from src.config.settings import load_config, project_path

log = logging.getLogger(__name__)

PROVINCE_PATTERN = re.compile(r"S[İI]VAS", re.IGNORECASE)

SOURCE = (
    "T.C. Tarim ve Orman Bakanligi, Iklim, Fenolojik Durum ve Sulama "
    "Izleme Istatistikleri, Tablo-1 Il Duzeyi Fenolojik Gozlem Raporu"
)


def parse_one_xlsx(path: Path) -> dict | None:
    """Extract the Sivas row from one ministry phenology xlsx file.

    Returns a dict with keys: month, stage_tr, observation_tr, source_file,
    or None if no Sivas row is found.
    """
    df = pd.read_excel(path, header=None, engine="openpyxl")

    for _, row in df.iterrows():
        cell = row.iloc[0]
        if pd.isna(cell) or not isinstance(cell, str):
            continue
        if PROVINCE_PATTERN.search(cell):
            stage_tr = str(row.iloc[1]).strip() if pd.notna(row.iloc[1]) else ""
            obs_tr = str(row.iloc[2]).strip() if len(row) > 2 and pd.notna(row.iloc[2]) else ""
            # Extract month from filename: ministry_phenology_YYYY-MM.xlsx
            m = re.search(r"(\d{4}-\d{2})", path.name)
            month = m.group(1) if m else path.stem
            return {
                "month": month,
                "stage_tr": stage_tr,
                "observation_tr": obs_tr,
                "source_file": path.name,
            }
    return None


def build_csv(reports_dir: Path | None = None, dest: Path | None = None) -> pd.DataFrame:
    """Read all ministry_phenology_*.xlsx files and build a consolidated CSV.

    Parameters
    ----------
    reports_dir : Path, optional
        Directory containing the xlsx files. Defaults to data/external/reports/.
    dest : Path, optional
        Output CSV path. Defaults to data/external/reports/sivas_phenology_2024_25.csv.

    Returns
    -------
    pd.DataFrame with one row per month.
    """
    if reports_dir is None:
        reports_dir = project_path("data/external/reports")
    if dest is None:
        dest = reports_dir / "sivas_phenology_2024_25.csv"

    xlsx_files = sorted(reports_dir.glob("ministry_phenology_*.xlsx"))
    if not xlsx_files:
        raise FileNotFoundError(f"No ministry_phenology_*.xlsx files in {reports_dir}")

    rows = []
    for f in xlsx_files:
        result = parse_one_xlsx(f)
        if result is None:
            log.warning("No Sivas row found in %s", f.name)
        else:
            rows.append(result)

    df = pd.DataFrame(rows)
    df["source"] = SOURCE
    df = df.sort_values("month").reset_index(drop=True)

    # Join English translations if available
    trans_path = reports_dir / "sivas_phenology_translations.csv"
    if trans_path.exists():
        trans = pd.read_csv(trans_path)
        df = df.merge(trans[["month", "stage_en", "observation_en"]],
                       on="month", how="left")
        log.info("Joined English translations from %s", trans_path.name)

    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    log.info("Wrote %s (%d months)", dest, len(df))
    return df


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="Print and validate only, don't write CSV")
    args = ap.parse_args()

    df = build_csv()
    print(f"\n{'month':<10} {'stage_tr':<60} {'source_file'}")
    print("-" * 100)
    for _, r in df.iterrows():
        print(f"{r['month']:<10} {r['stage_tr'][:58]:<60} {r['source_file']}")

    if args.check:
        assert len(df) == 8, f"Expected 8 months, got {len(df)}"
        assert df["month"].is_unique, "Duplicate months"
        print("\nValidation passed: 8 unique months.")


if __name__ == "__main__":
    main()
