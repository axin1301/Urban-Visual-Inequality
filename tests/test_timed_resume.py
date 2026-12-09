"""CPU-only tests for durable timing and resume behavior."""
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_progress_checkpoint_and_resume(tmp_path):
    sat, stv = tmp_path / "sat.sqlite", tmp_path / "stv.sqlite"
    with sqlite3.connect(sat) as db:
        db.executescript("""
        CREATE TABLE cbg(city_name TEXT, cbg_code TEXT, year INTEGER,
            source_year INTEGER, status TEXT, image_id TEXT);
        CREATE TABLE images(image_id TEXT, png BLOB);
        INSERT INTO cbg VALUES('Boston city','250250001001',2020,2020,'ready','s');
        INSERT INTO images VALUES('s',x'89504e47');
        """)
    with sqlite3.connect(stv) as db:
        db.executescript("""
        CREATE TABLE cbg(cbg_id INTEGER,city_name TEXT,cbg_code TEXT,
            year INTEGER,source_year INTEGER);
        CREATE TABLE view_cbg(cbg_id INTEGER,view_id INTEGER);
        CREATE TABLE views(view_id INTEGER,image_id TEXT,latitude REAL,longitude REAL);
        CREATE TABLE images(view_id INTEGER,image BLOB);
        INSERT INTO cbg VALUES(1,'Boston city','250250001001',2020,2020);
        INSERT INTO view_cbg VALUES(1,100);
        INSERT INTO views VALUES(100,'image',42.3,-71);
        INSERT INTO images VALUES(100,x'ffd8ff');
        """)
    output=tmp_path/"shard_0.jsonl"
    progress=tmp_path/"progress_0.json"
    cmd=[
        sys.executable, str(ROOT/"scripts/pilot_sqlite.py"),
        "--city","Boston city", "--sat-db",str(sat), "--stv-db",str(stv),
        "--config",str(ROOT/"configs/pilot_2gpu.json"),
        "--out",str(output), "--progress-file",str(progress),
        "--log-every","1","--dry-run"
    ]
    first=subprocess.run(cmd,capture_output=True,text=True,check=True)
    records=[json.loads(line) for line in output.read_text().splitlines()]
    status=json.loads(progress.read_text())
    assert len(records)==6
    assert status["total"]==6
    assert status["done"]==0  # planned is not a successful inference
    assert status["state"]=="complete"  # planning ended, not real inference
    assert records[0]["elapsed_seconds"]>=0
    assert records[0]["finished_at_utc"]
    assert "ETA=" in first.stdout
    # Simulate that one previously completed task came from a real inference.
    successful={**records[0],"status":"ok","text":"done"}
    with output.open("a") as out:
        out.write(json.dumps(successful)+"\n")
    # Dry-run repeats planned task keys only when status != planned;
    # previously successful task should be counted as complete.
    subprocess.run(cmd,capture_output=True,text=True,check=True)
    last=json.loads(progress.read_text())
    assert last["prior_done"]==6  # five planned + one ok during dry-run
    assert last["total"]==6
    assert last["pending"]==0
