"""CPU-only tests for data plumbing, score aggregation, paired sample checks."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
def script(name):
    p=ROOT/"scripts"/name
    spec=importlib.util.spec_from_file_location(name[:-3],p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def example(geoid,condition):
    return {"geoid":geoid,"condition":condition,"status":"ok",
        "sat_records":[{"image_id":"sat-1"}],
        "stv_records":[{"view_id":"stv-1"}],
        "structured":{"assessments":[{"concept":"vacant_or_open_lot",
            "status":"present","image_ids":["SAT_1"]}]}}


def test_paired_score_report(tmp_path,capsys):
    m=script("report_independent_visual_ml.py")
    old=tmp_path/"old.jsonl"
    new=tmp_path/"new.jsonl"
    images=tmp_path/"scores.jsonl"
    gid="250250001001"
    baseline=[example(gid,"SAT"),example(gid,"FUSION")]
    treatment=[example(gid,"FUSION")]
    old.write_text("\n".join(map(json.dumps,baseline))+"\n")
    new.write_text("\n".join(map(json.dumps,treatment))+"\n")
    records=[]
    for source,name,margin in (("SAT","sat-1",.15),("STV","stv-1",-.10)):
        records.append({"geoid":gid,"source":source,
            "image_id":name,"image_label":source+"_1",
            "concept_scores":{"vacant_or_open_lot":{"margin":margin}}})
    images.write_text("\n".join(map(json.dumps,records))+"\n")
    m.run(old,new,images)
    out=capsys.readouterr().out
    assert "Paired CBGs: 1" in out
    assert "SAT-positive vacant/open-lot cases" in out
    assert "0.1500" in out


def test_mismatched_images_rejected(tmp_path):
    m=script("report_independent_visual_ml.py")
    old=example("250250001001","FUSION")
    new=example("250250001001","FUSION")
    new["sat_records"][0]["image_id"]="different"
    with pytest.raises(ValueError,match="Image sampling mismatch"):
        m.align({(old["geoid"],"FUSION"):old},
                {(new["geoid"],"FUSION"):new},{})


def test_checkpoint_logic(tmp_path):
    m=script("run_independent_visual_ml.py")
    a=tmp_path/"baseline.jsonl";a.write_text(json.dumps(example("250250001001","FUSION"))+"\n")
    got=m.read_baseline(a)
    assert list(got)==["250250001001"]
    sig=m.make_signature(a,{"device":"cpu"})
    assert len(sig["baseline_hash"])==64
