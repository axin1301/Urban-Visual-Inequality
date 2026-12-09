"""CPU-only structured JSON parsing, strict concept ordering, evidence image IDs."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("pilot_structured",ROOT/"scripts/pilot_sqlite.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def example():
    return {"modality":"FUSION","assessments":[{
        "concept":concept,"status":"uncertain","certainty":"low",
        "scope":"unknown","image_ids":[],"evidence":"Views do not establish this."
    } for concept in m.STRUCTURED_CONCEPTS],
    "narrative":"The supplied imagery shows mixed natural and constructed urban features. "
                "Some areas contain buildings and vegetation, while finer details "
                "may be unclear from the available viewpoints and resolutions."}


def test_complete_valid_json():
    item=example()
    item["assessments"][0].update(status="present",certainty="high",
                                  scope="some",image_ids=["STV_1"],
                                  evidence="Visible tree crowns near the road.")
    out,q=m.parse_structured_output(json.dumps(item),"FUSION",1,2)
    assert q["complete"],q
    assert out["assessments"][0]["image_ids"]==["STV_1"]


def test_wrong_ids_and_missing_concepts_rejected():
    item=example()
    item["assessments"][0].update(status="present",image_ids=["STV_9"])
    _,q=m.parse_structured_output(json.dumps(item),"FUSION",1,2)
    assert not q["complete"]
    assert "invalid_image_ids" in q["parse_errors"]
    item["assessments"].pop()
    _,q=m.parse_structured_output(json.dumps(item),"FUSION",1,2)
    assert "assessment_count_not_12" in q["parse_errors"]


def test_invalid_json_and_wrong_modality():
    out,q=m.parse_structured_output("not json","SAT",1,0)
    assert out is None and not q["complete"]
    item=example()
    _,q=m.parse_structured_output(json.dumps(item),"SAT",1,0)
    assert "modality_mismatch" in q["parse_errors"]


def test_prompt_files_present_and_config():
    for cond in ("sat","stv","fusion"):
        prompt=(ROOT/"prompts"/f"structured_{cond}.txt").read_text()
        assert "image_ids" in prompt
    cfg=json.loads((ROOT/"configs/structured_2gpu.json").read_text())
    assert cfg["prompts"]==["structured"]
    assert cfg["max_new_tokens"]>=2000
