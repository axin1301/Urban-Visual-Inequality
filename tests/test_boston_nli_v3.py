"""CPU-only v3 text-semantic guard tests; no transformers weights needed."""
import importlib.util
import sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
spec=importlib.util.spec_from_file_location("nli_v3",ROOT/"scripts/run_boston_nli_audit_v3.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def example(**kwargs):
    r=dict(rank=1,atom="There are parks.",fusion_clause="No parks are visible.",
           retrieval_score=.72,relation="same_concept",
           source_polarity="affirmed",target_polarity="negated",
           s2f_contradiction=.94,f2s_contradiction=.94,
           s2f_entailment=.01,f2s_entailment=.01)
    r.update(kwargs)
    return r


def test_negative_scope_survives_clause_split():
    sentence=("Outdoor amenities: No clearly identifiable recreation, green-space, "
              "or public gathering facilities are visible; only minimal "
              "street-side greenery and no playgrounds or sports fields.")
    atom,scope=m.source_atom(sentence,"green_space")
    assert scope in ("mixed_polarity_scope","negative_atom")
    assert m.guarded_label([example()],atom_scope=scope)[0]=="scope_ambiguous"


def test_negative_source_atom_and_uncertain_contrast():
    assert m.source_atom("No parks are visible.","parks")[1]=="negative_atom"
    assert m.source_atom(
        "Some buildings have peeling paint; however, others look maintained.",
        "facade_wear")[1]=="contrastive_context"


def test_same_domain_is_eligible_even_under_cosine_threshold():
    good=example(retrieval_score=.30,
                 s2f_contradiction=.01,f2s_contradiction=.01,
                 s2f_entailment=.92,f2s_entailment=.94,
                 fusion_clause="Parks are shown.")
    assert m.guarded_label([good],similarity=.55)[0]=="mutual_entailment_candidate"


def test_unrelated_low_relevance_abstains():
    assert m.guarded_label([example(relation="unrelated",retrieval_score=.20)])[0]==(
        "insufficient_relevant_evidence")


def test_entailment_wins_and_scope_abstains():
    positive=example(rank=2,s2f_contradiction=.01,f2s_contradiction=.01,
                     s2f_entailment=.92,f2s_entailment=.92,
                     fusion_clause="Parks are shown.")
    assert m.guarded_label([example(),positive])[0]=="mutual_entailment_candidate"
    assert m.guarded_label([example()],atom_scope="mixed_polarity_scope")[0]=="scope_ambiguous"


def test_qualified_contradiction_and_scope():
    assert m.guarded_label([example()])[0]=="qualified_contradiction_candidate"
    assert m.guarded_label([example(fusion_clause="No public parks are visible.")])[0]==(
        "semantic_relation_uncertain")


def test_source_id_and_selection():
    r=pd.Series(dict(geoid="250250001001",income_quintile=1,
                     source="SAT",prompt_type="open",concept="parks",
                     source_polarity="tentative",source_sentence="Some parks may be visible."))
    assert m.claim_id(r)==m.claim_id(r)
    pool=["There are parks.","Buildings predominate."]
    retrieved=m.choose_candidates("Several parks.","parks",pool,None,None,2)
    assert retrieved[0][2]=="same_concept"
