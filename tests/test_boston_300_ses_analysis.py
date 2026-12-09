"""CPU-only synthetic tests for Boston SES text analysis."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
spec=importlib.util.spec_from_file_location("ses_analysis", ROOT/"scripts/analyze_boston_300_ses.py")
analysis=importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_paired_contrast_and_concept_detection():
    records = [
        analysis.text_row("Boston city","250250001001","SAT","open",
            {"text":"Dense tree canopy is visible.", "sat_records":[{"image_id":"s1"}]}),
        analysis.text_row("Boston city","250250001001","STV","open",
            {"text":"There are a few shrubs and brick buildings.", "stv_records":[{"view_id":1}]}),
        analysis.text_row("Boston city","250250001001","FUSION","open",
            {"text":"Trees and shrubs occur throughout.", "sat_records":[{"image_id":"s1"}],
             "stv_records":[{"view_id":1}]})
    ]
    import pandas as pd
    df=pd.DataFrame(records)
    df["income_quintile"]=1
    assert df.loc[df.condition.eq("SAT"),"mentioned_trees"].iloc[0]==1
    assert df.loc[df.condition.eq("STV"),"mentioned_shrubs_hedges"].iloc[0]==1
    delta=analysis.add_delta(df,"word_count",["geoid","income_quintile","prompt_type"],"word_count")
    assert len(delta)==1
    assert delta.iloc[0]["word_count_fusion_minus_sat"] == (
        len("Trees and shrubs occur throughout.".split())-len("Dense tree canopy is visible.".split()))


def test_sample_income_quintiles_preserved(tmp_path):
    p=tmp_path/"sample.csv"
    p.write_text("city,geoid,income_quintile,median_household_income\n"
                 "Boston city,250250001001,5,120000\n")
    sample=analysis.load_sample(p,"Boston city")
    assert int(sample.iloc[0]["income_quintile"])==5
