#!/usr/bin/env python3
"""Exploratory CBG-level two-stage SES trends for Boston NLI v3.

Three distinct outcomes: finding a topical Fusion candidate, NLI support
among topical candidates, and scope abstention. SOURCE-POSITIVE denominator.
No spatial dependence adjustment; not confirmation of model bias.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

LEVELS=("SAT","STV")
SUPPORTED={"mutual_entailment_candidate","source_entails_fusion_candidate",
           "fusion_entails_source_candidate"}
RETRIEVED={"same_concept_candidates","related_concept_candidates"}
KEY=["geoid","income_quintile","source","prompt_type","concept"]


def summarize_cbg(df):
    cols=set(KEY+["claim_id","label","retrieval_stage","atom_scope"])
    if not cols.issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(cols-set(df.columns))}")
    d=df.copy()
    d["retrieved"]=d.retrieval_stage.isin(RETRIEVED).astype(int)
    d["supported"]=d.label.isin(SUPPORTED).astype(int)
    d["abstained"]=d.label.eq("scope_ambiguous").astype(int)
    d["unsupported_or_uncertain"]=(~d.label.isin(SUPPORTED)).astype(int)
    out=d.groupby(KEY,observed=True).agg(
        n_claims=("claim_id","nunique"),
        n_retrieved=("retrieved","sum"),
        n_supported=("supported","sum"),
        retrieval_rate=("retrieved","mean"),
        supported_all_rate=("supported","mean"),
        abstention_rate=("abstained","mean")).reset_index()
    out["supported_given_retrieved"] = np.where(
        out.n_retrieved>0,out.n_supported/out.n_retrieved,np.nan)
    return out


def slope(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    x=x-x.mean()
    den=float(np.dot(x,x))
    return float(np.dot(x,y-y.mean())/den) if den else np.nan


def trends(cbg,permutations=2000,seed=42):
    if permutations<1:raise ValueError("permutations must be positive")
    distinct=cbg[["geoid","income_quintile"]].drop_duplicates()
    if distinct.geoid.duplicated().any():
        raise ValueError("Inconsistent SES for a CBG")
    levels=distinct.income_quintile.to_numpy(dtype=int)
    lookup=dict(zip(distinct.geoid,range(len(distinct))))
    rng=np.random.default_rng(seed)
    perms=[rng.permutation(levels) for _ in range(permutations)]
    rows=[]
    for (view,style,concept),g in cbg.groupby(
        ["source","prompt_type","concept"],observed=True):
        indices=np.array([lookup[x] for x in g.geoid],dtype=int)
        for outcome in ("retrieval_rate","supported_all_rate",
                        "supported_given_retrieved","abstention_rate"):
            good=g[outcome].notna()
            x=g.loc[good,"income_quintile"].to_numpy(dtype=float)
            y=g.loc[good,outcome].to_numpy(dtype=float)
            idx=indices[np.asarray(good)]
            if len(x)<15 or len(np.unique(x))<3:
                continue
            observed=slope(x,y)
            null=np.asarray([slope(p[idx],y) for p in perms])
            p_value=(1+np.sum(abs(null)>=abs(observed)))/(permutations+1)
            q1=y[x==1];q5=y[x==5]
            rows.append(dict(source=view,prompt_type=style,concept=concept,
                             outcome=outcome,n_cbgs=len(x),
                             n_q1=len(q1),n_q5=len(q5),
                             q1_mean=float(q1.mean()) if len(q1) else np.nan,
                             q5_mean=float(q5.mean()) if len(q5) else np.nan,
                             q5_minus_q1=float(q5.mean()-q1.mean())
                             if len(q1) and len(q5) else np.nan,
                             income_quintile_slope=observed,
                             permutation_p=float(p_value)))
    out=pd.DataFrame(rows)
    if not out.empty:
        out["exploratory_fdr_bh_q"]=multipletests(out.permutation_p,method="fdr_bh")[1]
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims",type=Path,required=True)
    parser.add_argument("--outdir",type=Path,required=True)
    parser.add_argument("--permutations",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=42)
    a=parser.parse_args()
    d=pd.read_csv(a.claims,dtype={"geoid":str})
    if d.label.eq("prepared_only").any():
        parser.error("Cannot analyze prepare-only output")
    cbg=summarize_cbg(d)
    trend=trends(cbg,a.permutations,a.seed)
    a.outdir.mkdir(parents=True,exist_ok=True)
    cbg.to_csv(a.outdir/"cbg_two_stage_metrics.csv",index=False)
    trend.to_csv(a.outdir/"ses_two_stage_tests.csv",index=False)
    summary={
        "n_source_claims":len(d),"n_cbgs":int(cbg.geoid.nunique()),
        "tests":len(trend),"permutations":a.permutations,"seed":a.seed,
        "retrieval_stages":d.retrieval_stage.value_counts().to_dict(),
        "labels":d.label.value_counts().to_dict(),
        "warnings":[
            "All outcomes are conditioned on a source claim being detected.",
            "Retrieval and supported entailment are separate stages.",
            "SES label permutations ignore geographical spatial autocorrelation.",
            "Top-k text retrieval and NLI are not image-grounding truth.",
            "FDR family is exploratory and selected after earlier Boston analyses."
        ]}
    (a.outdir/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    main()
