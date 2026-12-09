"""CPU-only tests for text-based cross-view comparison (no model weights)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cross_view", ROOT / "scripts/analyze_cross_view_retention.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def six_lines(values):
    return "\n".join(
        f"{i}. {label}: {values.get(label, 'Not assessable')}"
        for i, label in enumerate(audit.DIMENSIONS, 1)
    )


def test_dimension_parser():
    parsed = audit.split_dimensions(six_lines({"Vegetation": "Trees are visible."}))
    assert parsed["Vegetation"] == "Trees are visible."
    assert parsed["Building condition"] == "Not assessable"
    assert audit.split_dimensions("1. Vegetation: Trees") is None


def test_negation_not_counted_as_presence():
    assert audit.concept_mentions("No parks or playgrounds are visible.")["parks"] == "negated"
    assert audit.concept_mentions("No parks or playgrounds are visible.")["playgrounds"] == "negated"
    assert audit.concept_mentions("Parks are not visible.")["parks"] == "negated"
    assert audit.concept_mentions("A playground is visible.")["playgrounds"] == "affirmed"
    assert audit.concept_mentions("A possible park is visible.")["parks"] == "tentative"


def test_candidate_screening():
    texts = {
        "SAT": six_lines({
            "Vegetation": "Trees are visible.",
            "Outdoor amenities": "A sports field is visible.",
        }),
        "STV": six_lines({
            "Vegetation": "Trees and shrubs are visible.",
            "Outdoor amenities": "No playgrounds or parks visible.",
        }),
        "FUSION": six_lines({
            "Vegetation": "Trees and shrubs are visible.",
            "Outdoor amenities": "No playgrounds or parks visible.",
        }),
    }
    records = {
        ("Boston city", "250250001001", mode, "standardized"): {
            "text": text,
            "sat_records": [1] if mode != "STV" else [],
            "stv_records": list(range(8)) if mode != "SAT" else [],
        } for mode, text in texts.items()
    }
    groups, coverage, dimensions, candidates = audit.analyze(records)
    assert len(groups) == 1
    assert len(dimensions) == 18
    assert coverage[0]["sat_images"] == 1
    missed = [x for x in candidates if x["source"] == "SAT" and x["concept"] == "sports_fields"]
    assert len(missed) == 1
    assert missed[0]["retention_flag"] == "no_affirmative_lexical_match"
    assert not [x for x in candidates if x["source"] == "STV" and x["concept"] == "parks"]
