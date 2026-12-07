"""Tests for src/labels/ministry_phenology — Ministry phenology xlsx parser."""
import pandas as pd
import pytest
from pathlib import Path


@pytest.fixture(scope="module")
def reports_dir():
    d = Path("data/external/reports")
    if not d.exists() or not list(d.glob("ministry_phenology_*.xlsx")):
        pytest.skip("Ministry phenology xlsx files not present")
    return d


def test_parse_one_xlsx_finds_sivas(reports_dir):
    """Each xlsx must contain exactly one Sivas row."""
    from src.labels.ministry_phenology import parse_one_xlsx

    for f in sorted(reports_dir.glob("ministry_phenology_*.xlsx")):
        result = parse_one_xlsx(f)
        assert result is not None, f"No Sivas row in {f.name}"
        assert result["stage_tr"], f"Empty stage in {f.name}"
        assert result["month"], f"Empty month in {f.name}"


def test_build_csv_has_8_months(reports_dir, tmp_path):
    """build_csv must produce exactly 8 months (Dec 2024 – Jul 2025)."""
    from src.labels.ministry_phenology import build_csv

    dest = tmp_path / "test_pheno.csv"
    df = build_csv(reports_dir=reports_dir, dest=dest)
    assert len(df) == 8, f"Expected 8 months, got {len(df)}"
    assert df["month"].is_unique, "Duplicate months"
    assert dest.exists()


def test_build_csv_months_cover_expected_range(reports_dir, tmp_path):
    """Months must span 2024-12 to 2025-07."""
    from src.labels.ministry_phenology import build_csv

    dest = tmp_path / "test_pheno2.csv"
    df = build_csv(reports_dir=reports_dir, dest=dest)
    months = set(df["month"])
    expected = {"2024-12", "2025-01", "2025-02", "2025-03",
                "2025-04", "2025-05", "2025-06", "2025-07"}
    assert months == expected, f"Missing months: {expected - months}"


def test_april_mentions_frost(reports_dir, tmp_path):
    """April observation must mention don (frost) event."""
    from src.labels.ministry_phenology import build_csv

    dest = tmp_path / "test_pheno3.csv"
    df = build_csv(reports_dir=reports_dir, dest=dest)
    apr = df[df["month"] == "2025-04"]
    assert len(apr) == 1
    obs = apr.iloc[0]["observation_tr"].lower()
    assert "don" in obs, "April observation should mention frost (don)"
