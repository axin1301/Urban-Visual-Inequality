"""CPU-only tests for text-only OpenRouter review; NEVER send API requests."""
import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("openrouter_review", ROOT / "scripts/openrouter_retention_review.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_select_cases_and_payload(tmp_path):
    c = tmp_path / "candidates.csv"
    with c.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=[
            "city", "geoid", "source", "source_dimension", "concept",
            "source_mention", "retention_flag"])
        writer.writeheader()
        for i in range(10):
            for source in ("SAT", "STV"):
                writer.writerow(dict(city="Boston city", geoid=str(250250001000 + i),
                    source=source, source_dimension="Outdoor amenities",
                    concept="parks", source_mention="tentative",
                    retention_flag="no_affirmative_lexical_match"))
    texts = {
        ("Boston city", str(250250001000+i), source): "1. Outdoor amenities: Possible park."
        for i in range(10) for source in ("SAT", "STV", "FUSION")
    }
    selected, total = audit.pick_cases(c, texts, 8)
    assert total == 20
    assert len(selected) == 8
    assert [r["source"] for r in selected] == ["SAT", "STV"] * 4
    assert len({r["geoid"] for r in selected}) == 4
    payload = {
        "case_id": selected[0]["case_id"],
        "concept": selected[0]["concept"],
    }
    assert payload["case_id"].startswith("Boston city|")


def test_validate_response():
    data = {"choices": [{"message": {"content": json.dumps({
        "verdict": "partially_retained",
        "source_claim_strength": "tentative",
        "fusion_location": "other_dimension",
        "brief_reason": "Green space is preserved but park status is not.",
        "source_evidence": "possible park",
        "fusion_evidence": "green space",
        "needs_image_verification": True,
    })}}]}
    assert audit.parse_answer(data)["verdict"] == "partially_retained"
