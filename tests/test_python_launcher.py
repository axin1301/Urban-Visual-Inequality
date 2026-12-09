"""CPU-only integration test for python-based 4x2 launcher, using synthetic SQLite DBs."""
import csv
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_python_launcher_dry_run_and_resume(tmp_path):
    sat = tmp_path / "sat.sqlite"
    stv = tmp_path / "stv.sqlite"
    lookup = tmp_path / "lookup.csv"
    with sqlite3.connect(sat) as db:
        db.executescript("""
        CREATE TABLE cbg(city_name TEXT, city_geoid TEXT, cbg_code TEXT,
            year INTEGER, source_year INTEGER, status TEXT, image_id TEXT);
        CREATE TABLE images(image_id TEXT, png BLOB);
        INSERT INTO cbg VALUES('Boston city','25070','250250001001',
            2020,2019,'ready','sat1');
        INSERT INTO images VALUES('sat1',x'89504e47');
        """)
    with sqlite3.connect(stv) as db:
        db.executescript("""
        CREATE TABLE cbg(cbg_id INTEGER,city_name TEXT,city_geoid TEXT,
            cbg_code TEXT, year INTEGER, source_year INTEGER);
        CREATE TABLE view_cbg(cbg_id INTEGER,view_id TEXT);
        CREATE TABLE views(view_id TEXT,image_id TEXT,latitude REAL,longitude REAL);
        CREATE TABLE images(view_id TEXT,image BLOB);
        INSERT INTO cbg VALUES(1,'Boston city','25070','250250001001',2020,2019);
        INSERT INTO view_cbg VALUES(1,'view_1');
        INSERT INTO views VALUES('view_1','pano_1',42,-71);
        INSERT INTO images VALUES('view_1',x'ffd8ff');
        """)
    with lookup.open("w", newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=["City Name","CBG Code"])
        writer.writeheader()
        writer.writerow({"City Name":"Boston city","CBG Code":"250250001001"})
    out = tmp_path / "run"
    cmd=[
        sys.executable,str(ROOT/"scripts/run_city_4x2.py"),
        "--sat-db",str(sat),"--stv-db",str(stv),"--lookup",str(lookup),
        "--outdir",str(out),"--max-cbgs","1","--dry-run",
    ]
    subprocess.run(cmd, check=True)
    subprocess.run(cmd, check=True)
    combined=[json.loads(x) for x in (out/"combined.jsonl").read_text().splitlines()]
    assert len(combined)==6
    assert {x["condition"] for x in combined}=={"SAT","STV","FUSION"}
    assert all(x["status"]=="planned" for x in combined)
    assert all((out/f"shard_{i}.jsonl").is_file() for i in range(4))
