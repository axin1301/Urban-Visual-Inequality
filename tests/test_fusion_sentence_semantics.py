"""Tests for sentence-level semantic-screening decisions (no GPU)."""
import importlib.util
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
spec=importlib.util.spec_from_file_location("fusion_semantics",ROOT/"scripts/analyze_fusion_sentence_semantics.py")
analysis=importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_same_concept():
    label,text,sim,pol=analysis.compare_sentence(
        "parks","A park is visible.",["A park appears near the roads.","Buildings dominate."])
    assert label=="same_concept_mentioned"
    assert "park" in text
    assert pol in ("affirmed","tentative")


def test_park_to_green_space_is_generalization_candidate():
    label,text,sim,pol=analysis.compare_sentence(
        "parks","Several parks are visible.",["The imagery shows green spaces."])
    assert label=="possible_generalization"
    assert "green spaces" in text


def test_unmatched_and_no_imagined_entailment():
    label,text,sim,pol=analysis.compare_sentence(
        "parks","Several parks are visible.",["Roads and buildings dominate."])
    assert label=="no_concept_counterpart"
    assert sim!=sim  # No embedding score is invented.


def test_load_results_prefers_latest_success(tmp_path):
    import json
    p=tmp_path/"combined.jsonl"
    rec={"geoid":"250250001001","condition":"SAT","prompt_type":"open",
         "status":"ok","text":"trees"}
    with p.open("w") as f:
        f.write(json.dumps(rec)+"\n")
        f.write(json.dumps({**rec,"status":"incomplete","text":"later failure"})+"\n")
    rows,states=analysis.read_results(p)
    assert rows[("250250001001","SAT","open")]["text"]=="trees"
    assert states=={"ok":1,"incomplete":1}
