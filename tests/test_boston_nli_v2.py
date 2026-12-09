"""Model-free CPU tests for cautious clause NLI v2. Run: pytest -q tests/test_boston_nli_v2.py"""
import importlib.util
import sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
spec=importlib.util.spec_from_file_location("nli_v2",ROOT/"scripts/run_boston_nli_audit_v2.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def score(ent=.02,contra=.02):
    return {"entailment":ent,"contradiction":contra,"neutral":1-ent-contra}

def base(**changes):
    v=dict(rank=1,atom="There are parks.",fusion_clause="No parks are visible.",
           retrieval_score=.72,relation="same_concept",
           source_polarity="affirmed",target_polarity="negated",
           s2f_contradiction=.94,f2s_contradiction=.94,
           s2f_entailment=.01,f2s_entailment=.01)
    v.update(changes)
    return v

def test_split_and_atom():
    source="Some facades are in good repair; however, several buildings have peeling paint."
    assert len(m.split_clauses(source))==2
    atom=m.source_atom(source,"facade_wear")
    assert "peeling paint" in atom

def test_low_relevance_cannot_be_contradiction():
    label,_=m.guarded_label([base(retrieval_score=.30)],.8,.55)
    assert label=="insufficient_relevant_evidence"

def test_tentative_and_publicness_qualifier_abstain():
    label,_=m.guarded_label([base(source_polarity="tentative")],.8,.55)
    assert label=="uncertain"
    label,_=m.guarded_label([base(fusion_clause="No public parks are visible.")],.8,.55)
    assert label=="uncertain"

def test_positive_entailment_overrides_other_candidate_contradiction():
    evidence=base(rank=2,fusion_clause="There are parks.",target_polarity="affirmed",
                  s2f_contradiction=.01,f2s_contradiction=.01,
                  s2f_entailment=.92,f2s_entailment=.90)
    label,best=m.guarded_label([base(),evidence],.8,.55)
    assert label=="mutual_entailment_candidate"
    assert best["rank"]==2

def test_qualified_contradiction_needs_same_domain():
    label,_=m.guarded_label([base()],.8,.55)
    assert label=="qualified_contradiction_candidate"
    label,_=m.guarded_label([base(relation="unrelated")],.8,.55)
    assert label=="insufficient_relevant_evidence"

def test_directionality_and_candidate_clauses():
    row=base(fusion_clause="There are green spaces.",
             target_polarity="unknown",relation="related_concept",
             s2f_contradiction=.01,f2s_contradiction=.01,
             s2f_entailment=.92,f2s_entailment=.05)
    assert m.guarded_label([row],.8,.55)[0]=="source_entails_fusion_candidate"
    assert m.domain_relation("parks","There are several green spaces.")[0]=="related_concept"
    assert len(m.candidate_clauses(["One facade is intact; however, another has peeling paint."]))==2

def test_claim_id_deterministic():
    row=pd.Series(dict(geoid="250250001001",income_quintile=1,
                       source="SAT",prompt_type="open",concept="parks",
                       source_polarity="tentative",source_sentence="Some parks may be visible."))
    assert m.claim_id(row)==m.claim_id(row)
