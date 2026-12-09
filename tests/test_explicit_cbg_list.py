"""CPU-only tests for explicit CBG sample selection."""
import csv
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pilot_sqlite", ROOT / "scripts/pilot_sqlite.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def test_cbg_list(tmp_path):
    p = tmp_path / "sample.csv"
    with p.open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=["city", "geoid", "income_quintile"])
        writer.writeheader()
        writer.writerow({"city": "Boston city", "geoid": "250250001001", "income_quintile": 1})
        writer.writerow({"city": "Boston city", "geoid": "250250001002", "income_quintile": 5})
    assert pilot.read_cbg_list(p, "Boston city") == {"250250001001", "250250001002"}


def test_cbg_list_fails_on_duplicates(tmp_path):
    p=tmp_path / "sample.csv"
    p.write_text("geoid\n250250001001\n250250001001\n")
    try:
        pilot.read_cbg_list(p, "Boston city")
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("Expected duplicate GEOID rejection")
