"""CPU-only tests for Boston SES coverage audit using synthetic SQLite / ACS."""
import csv
import importlib.util
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ses_audit", ROOT / "scripts/audit_boston_ses_sqlite.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_quintiles_and_paired_sampling(tmp_path):
    lookup = tmp_path / "lookup.csv"
    acs = tmp_path / "acs.csv"
    sat = tmp_path / "sat.sqlite"
    stv = tmp_path / "stv.sqlite"
    geoids = [f"25025000{i:04d}" for i in range(1, 11)]
    with lookup.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["City Name", "CBG Code"])
        writer.writeheader()
        for geoid in geoids:
            writer.writerow({"City Name": "Boston city", "CBG Code": geoid})
    with acs.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["geoid", "median_household_income", "income_moe90"])
        writer.writeheader()
        for i, geoid in enumerate(geoids):
            writer.writerow({"geoid": geoid, "median_household_income": (i+1)*10000, "income_moe90": 1000})
    with sqlite3.connect(sat) as db:
        db.executescript("""
        CREATE TABLE cbg(city_name TEXT, cbg_code TEXT, status TEXT, image_id TEXT);
        CREATE TABLE images(image_id TEXT, png BLOB);
        """)
        db.executemany("INSERT INTO cbg VALUES('Boston city',?,'ready',?)",
                       [(x, f"s{x}") for x in geoids[:-1]])
        db.executemany("INSERT INTO images VALUES(?,x'1234')",
                       [(f"s{x}",) for x in geoids[:-1]])
    with sqlite3.connect(stv) as db:
        db.executescript("""
        CREATE TABLE cbg(cbg_id INTEGER, city_name TEXT, cbg_code TEXT);
        CREATE TABLE view_cbg(cbg_id INTEGER, view_id TEXT);
        CREATE TABLE views(view_id TEXT, image_id TEXT);
        CREATE TABLE images(view_id TEXT, image BLOB);
        """)
        for i, geoid in enumerate(geoids[:-2]):
            db.execute("INSERT INTO cbg VALUES(?,'Boston city',?)", (i, geoid))
            db.execute("INSERT INTO view_cbg VALUES(?,?)", (i, f"v{i}"))
            db.execute("INSERT INTO views VALUES(?,?)", (f"v{i}", f"p{i}"))
            db.execute("INSERT INTO images VALUES(?,x'5678')", (f"v{i}",))
    rows, selected, groups, summary = audit.audit(
        "Boston city", lookup, acs, sat, stv, per_quintile=1, seed=42)
    assert len(rows) == 10
    assert summary["sat_cbgs"] == 9
    assert summary["stv_cbgs"] == 8
    assert summary["paired_cbgs"] == 8
    assert summary["acs_matched_valid"] == 10
    assert summary["selected_total"] == 4  # Fifth group has no paired image CBG
    assert sum(r["selected_cbgs"] for r in groups) == 4
    assert [r["geoid"] for r in selected] == [r["geoid"] for r in audit.audit(
        "Boston city", lookup, acs, sat, stv, 1, 42)[1]]
