"""CPU-only, no-model tests of bidirectional NLI audit plumbing."""
import importlib.util
import sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("nli_audit",ROOT/"scripts/run_boston_nli_audit.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def test_directional_nli():
    assert m.label_indices({0:"contradiction",1:"entailment",2:"neutral"}) == {
        "contradiction":0,"entailment":1,"neutral":2}
    source_to_fusion=dict(entailment=.94,neutral=.05,contradiction=.01)
    fusion_to_source=dict(entailment=.04,neutral=.95,contradiction=.01)
    assert m.classify(source_to_fusion,fusion_to_source,"affirmed") == \
           "source_entails_fusion_candidate"
    assert m.classify(fusion_to_source,source_to_fusion,"affirmed") == \
           "fusion_entails_source_candidate"

def test_candidates_and_model_scores():
    original=pd.DataFrame([{
        "geoid":"250250001001","income_quintile":1,
        "source":"SAT","prompt_type":"open","concept":"parks",
        "source_polarity":"tentative","source_sentence":"The imagery may show parks.",
        "fusion_sentence":"The imagery shows green spaces."
    }])
    claims=m.select_claims(original,100)
    fusion={("250250001001","open"):[
        "Dense buildings dominate.","The imagery shows green spaces."]}
    candidates=m.build_candidates(claims,original,full=fusion,k=2)
    assert len(candidates)==2
    assert candidates.iloc[0]["fusion_sentence"]=="The imagery shows green spaces."
    forward=dict(entailment=.9,neutral=.09,contradiction=.01)
    backward=dict(entailment=.1,neutral=.89,contradiction=.01)
    raw=[forward,backward,forward,backward]
    scored,selected=m.score_and_aggregate(candidates,raw,.8)
    assert len(scored)==2
    assert len(selected)==1
    assert selected.iloc[0]["nli_label"]=="source_entails_fusion_candidate"

def test_absent_candidate_is_not_assumed_omission():
    original=pd.DataFrame([{
        "geoid":"250250001001","income_quintile":1,"source":"SAT",
        "prompt_type":"open","concept":"parks","source_polarity":"affirmed",
        "source_sentence":"A park is shown.","fusion_sentence":""
    }])
    claims=m.select_claims(original,100)
    candidates=m.build_candidates(claims,original,full={},k=2)
    _,selected=m.score_and_aggregate(candidates,[],.8)
    assert selected.iloc[0]["nli_label"]=="no_candidate"
