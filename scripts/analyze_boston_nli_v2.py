#!/usr/bin/env python3
"""Exploratory CBG-unit SES trend analysis for conservative NLI v2 outputs.

Avoid treating source clauses as independent samples. Permutes income labels
across CBGs, retains all text modalities/concepts per CBG, reports BH-adjusted
p values across the declared comparison family. No causal inference.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

CONFIRMED=("mutual_entailment_candidate","source_entails_fusion_candidate",
           "fusion_entails_source_candidate")
UNCERTAIN=("uncertain","insufficient_relevant_evidence","no_candidate")
GROUP=["geoid","income_quintile","source","prompt_type","concept"]

def cbg_summary(df):
    d=df.copy()
    d["entailed"]=d.label.isin(CONFIRMED).astype(int)
    d["uncertain"]=d.label.isin(UNCERTAIN).astype(int)
    d["contradiction"]=d.label.eq("qualified_contradiction_candidate").astype(int)
    return d.groupby(GROUP,observed=True).agg(
        n_source_claims=("claim_id","nunique"),
        entail_rate=("entailed","mean"),
        uncertain_rate=("uncertain","mean"),
        contradiction_rate=("contradiction","mean")
    ).reset_index()

def slope(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    x=x-x.mean()
    den=float(np.dot(x,x))
    return float(np.dot(x,y-y.mean())/den) if den else np.nan

def permute_trends(cbg,n_permutations=2000,seed=42):
    if n_permutations<1:raise ValueError("n_permutations must be positive")
    rng=np.random.default_rng(seed)
    q=cbg[["geoid","income_quintile"]].drop_duplicates()
    if q.geoid.duplicated().any():raise ValueError("Quintile differs within CBG")
    ids=q.geoid.to_numpy()
    levels=q.income_quintile.to_numpy(dtype=int)
    lookup=dict(zip(ids,range(len(ids))))
    permuted=np.stack([rng.permutation(levels) for _ in range(n_permutations)])
    output=[]
    for (view,style,concept),group in cbg.groupby(
        ["source","prompt_type","concept"],observed=True):
        indices=np.array([lookup[g] for g in group.geoid])
        for outcome in ("entail_rate","uncertain_rate","contradiction_rate"):
            y=group[outcome].to_numpy(dtype=float)
            x=group.income_quintile.to_numpy(dtype=float)
            observed=slope(x,y)
            if np.isnan(observed):continue
            alternative=np.array([slope(p[indices],y) for p in permuted])
            pvalue=(1+np.sum(abs(alternative)>=abs(observed)))/(n_permutations+1)
            q1=y[x==1];q5=y[x==5]
            output.append(dict(source=view,prompt_type=style,concept=concept,
                               outcome=outcome,n_cbgs=len(group),
                               q1_n=len(q1),q5_n=len(q5),
                               q1_mean=float(q1.mean()) if len(q1) else np.nan,
                               q5_mean=float(q5.mean()) if len(q5) else np.nan,
                               q5_minus_q1=float(q5.mean()-q1.mean())
                               if len(q1) and len(q5) else np.nan,
                               quintile_step_slope=observed,
                               permutation_p=float(pvalue)))
    df=pd.DataFrame(output)
    if not df.empty:
        from statsmodels.stats.multitest import multipletests
        df["exploratory_bh_q"]=multipletests(df.permutation_p,method="fdr_bh")[1]
    return df

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--claims",type=Path,required=True)
    p.add_argument("--outdir",type=Path,required=True)
    p.add_argument("--permutations",type=int,default=2000)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    d=pd.read_csv(a.claims,dtype={"geoid":str})
    required=set(GROUP+["label","claim_id"])
    if not required.issubset(d):p.error(f"Missing columns: {sorted(required-set(d.columns))}")
    if d.label.eq("prepared_only").any():p.error("NLI inference required; found prepare-only results")
    cbg=cbg_summary(d)
    trend=permute_trends(cbg,a.permutations,a.seed)
    a.outdir.mkdir(parents=True,exist_ok=True)
    cbg.to_csv(a.outdir/"cbg_aggregates.csv",index=False)
    trend.to_csv(a.outdir/"ses_trend_permutation.csv",index=False)
    (a.outdir/"summary.json").write_text(json.dumps({
        "n_cbgs":int(cbg.geoid.nunique()),"n_claims":int(len(d)),
        "n_tests":len(trend),"n_permutations":a.permutations,"seed":a.seed,
        "warnings":[
            "Pilot source claims are subsampled and source-positive; not population estimates.",
            "Permuting income labels among CBGs ignores spatial autocorrelation.",
            "BH q values apply only to this chosen exploratory family.",
            "NLI scores are not ground-truth visual facts."]
    },indent=2)+"\n")
    print(f"CBGs={cbg.geoid.nunique()}, tests={len(trend)}; output={a.outdir}")
if __name__=="__main__":main()
