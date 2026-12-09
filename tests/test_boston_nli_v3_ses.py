"""CPU-only tests for CBG-level two-stage NLI v3 denominators."""
import importlib.util
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("ses_v3",ROOT/"scripts/analyze_boston_nli_v3.py")
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def test_retrieval_and_entail_are_distinct():
    base={"geoid":"250250001001","income_quintile":1,"source":"SAT",
          "prompt_type":"open","concept":"parks","atom_scope":"clean"}
    rows=[
        {**base,"claim_id":"a","label":"mutual_entailment_candidate",
         "retrieval_stage":"same_concept_candidates"},
        {**base,"claim_id":"b","label":"insufficient_relevant_evidence",
         "retrieval_stage":"semantic_only_candidates"},
        {**base,"claim_id":"c","label":"semantic_relation_uncertain",
         "retrieval_stage":"related_concept_candidates"}
    ]
    cbg=mod.summarize_cbg(pd.DataFrame(rows))
    row=cbg.iloc[0]
    assert row.n_claims==3
    assert row.n_retrieved==2
    assert abs(row.retrieval_rate-2/3)<1e-8
    assert abs(row.supported_all_rate-1/3)<1e-8
    assert abs(row.supported_given_retrieved-.5)<1e-8
