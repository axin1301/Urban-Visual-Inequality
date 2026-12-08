import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("pilot_sqlite",ROOT/"scripts"/"pilot_sqlite.py")
pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)

def test_shards_are_disjoint_and_complete():
    geoids=[f"{i:012d}" for i in range(1000)]
    shards=[{g for g in geoids if pilot.shard_for_geoid(g,4)==worker} for worker in range(4)]
    assert set.union(*shards)==set(geoids)
    for i in range(4):
        for j in range(i+1,4): assert not shards[i]&shards[j]
    assert all(shards)

def test_merge_prefers_successful_records(tmp_path):
    a=tmp_path/"a.jsonl"; b=tmp_path/"b.jsonl"; out=tmp_path/"out.jsonl"
    a.write_text(json.dumps({"key":"0","status":"error"})+"\n"+json.dumps({"key":"0","status":"ok","text":"done"})+"\n")
    b.write_text(json.dumps({"key":"1","status":"ok","text":"done"})+"\n")
    subprocess.run([sys.executable,str(ROOT/"scripts/merge_pilot_shards.py"),
                    "--inputs",str(a),str(b),"--out",str(out)],check=True)
    records=[json.loads(line) for line in out.read_text().splitlines()]
    assert len(records)==2
    assert all(rec["status"]=="ok" for rec in records)
