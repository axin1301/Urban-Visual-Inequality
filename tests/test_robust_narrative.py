"""CPU-only tests for qualified semantic classification and exploratory contrasts."""
import importlib.util
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("robust",ROOT/"scripts/analyze_boston_robust_narrative.py")
analysis=importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)

def test_tentative_is_not_automatic_contradiction():
    row=pd.Series(dict(classification="possible_polarity_conflict",
                       source_polarity="tentative",concept="parks",
                       fusion_sentence="No public parks are visible."))
    assert analysis.classify_semantics(row)=="tentative_claim_vs_negative_claim"

def test_publicness_scope_qualifier():
    row=pd.Series(dict(classification="possible_polarity_conflict",
                       source_polarity="affirmed",concept="parks",
                       fusion_sentence="No public parks are visible."))
    assert analysis.classify_semantics(row)=="possible_publicness_or_visibility_scope_shift"

def test_repeated_geoid_condition_rejected():
    rows=pd.DataFrame([dict(geoid="250250001001",condition="SAT",
        prompt_type="open",income_quintile=1,word_count=100,stv_image_count=0)]*2)
    try:analysis.prepare_metrics(rows)
    except ValueError as exc:assert "Duplicated" in str(exc)
    else:raise AssertionError("Expected duplicate rejection")
