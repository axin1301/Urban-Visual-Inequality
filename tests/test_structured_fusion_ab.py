"""CPU-only controlled structured Fusion A/B comparison test."""
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("fusion_ab",ROOT/"scripts/compare_structured_fusion_prompts.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def assessment(concept,status="not_assessable",ids=None):
    return {"concept":concept,"status":status,"image_ids":ids or [],
            "certainty":"low","scope":"unknown","evidence":"No conclusive view."}


def record(geoid,condition,status="ok"):
    return {"geoid":geoid,"condition":condition,"status":status,
            "sat_records":[{"image_id":"sat_a"}],
            "stv_records":[{"view_id":"stv_a"}],
            "structured":{"assessments":[assessment(c) for c in m.CONCEPTS]}}


def test_paired_prompts_print_comparison(tmp_path,capsys):
    geoid="250250001001"
    baseline=tmp_path/"base.jsonl"
    treatment=tmp_path/"new.jsonl"
    sat=record(geoid,"SAT")
    sat["structured"]["assessments"][10]=assessment("vacant_or_open_lot","present",["SAT_1"])
    old=record(geoid,"FUSION")
    new=record(geoid,"FUSION")
    new["structured"]["assessments"][10]=assessment("vacant_or_open_lot","present",["SAT_1"])
    baseline.write_text("\n".join(json.dumps(x) for x in [sat,old])+"\n")
    treatment.write_text(json.dumps(new)+"\n")
    m.compare(baseline,treatment)
    text=capsys.readouterr().out
    assert "Paired GEOIDs 1" in text
    assert "SAT-present pairs=1" in text
    assert "old SAT-present pairs=1 -> {'not_assessable': 1}" in text
    assert "new SAT-present pairs=1 -> {'present': 1}" in text
