#!/usr/bin/env python3
"""Exploratory Boston SES × modality × prompt analysis from finished JSONL.

CPU only. Reports *language measurements*, never image-grounded environmental truth.
No ML model is loaded. Uses the exact SES quintiles in ses_pilot_sample.csv.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_cross_view_retention import (
    CONCEPTS, DIMENSIONS, concept_mentions, split_dimensions, evidence_status
)

CONDITIONS = ("SAT", "STV", "FUSION")
STYLES = ("open", "standardized")
CONCEPT_NAMES = tuple(CONCEPTS)
NEGATIONS = {"negated", "tentative", "affirmed"}


def load_inference(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    chosen = {}
    seen = Counter()
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{i}: invalid JSON") from exc
            key = (str(rec.get("city", "")), str(rec.get("geoid", "")),
                   rec.get("condition"), rec.get("prompt_type"))
            if key[2] not in CONDITIONS or key[3] not in STYLES:
                continue
            seen[rec.get("status", "unknown")] += 1
            if rec.get("status") == "ok" and (key not in chosen or chosen[key].get("status") != "ok"):
                chosen[key] = rec
    return chosen, dict(seen)


def load_sample(path, city):
    s = pd.read_csv(path, dtype={"geoid": str}, encoding="utf-8-sig")
    required = {"geoid", "income_quintile", "median_household_income"}
    if not required.issubset(s.columns):
        raise ValueError(f"Sample missing columns: {sorted(required-set(s.columns))}")
    if "city" in s:
        if not s["city"].astype(str).eq(city).all():
            raise ValueError("Sample contains another city")
    if s["geoid"].duplicated().any():
        raise ValueError("Duplicate sample GEOIDs")
    if not s["geoid"].str.fullmatch(r"\d{12}").all():
        raise ValueError("Expected 12-digit GEOIDs")
    s["income_quintile"] = pd.to_numeric(s["income_quintile"], errors="raise").astype(int)
    if not s["income_quintile"].between(1,5).all():
        raise ValueError("Income quintile must be 1..5")
    s["median_household_income"] = pd.to_numeric(s["median_household_income"], errors="coerce")
    if s["median_household_income"].isna().any() or (s["median_household_income"] <= 0).any():
        raise ValueError("All sampled CBGs require positive household income")
    return s


def text_row(city, geoid, cond, style, r):
    raw = r.get("text") or ""
    words = len(raw.split())
    concepts = concept_mentions(raw) if style=="open" else {}
    row = {
        "city": city, "geoid": geoid, "condition": cond, "prompt_type": style,
        "word_count": words, "char_count": len(raw), "sentences_approx": len(re.findall(r"[.!?]+",raw)),
        "sat_image_count": len(r.get("sat_records") or []),
        "stv_image_count": len(r.get("stv_records") or []),
        "generated_tokens": (r.get("quality") or {}).get("generated_tokens"),
        "hit_token_limit": bool((r.get("quality") or {}).get("hit_token_limit", False)),
        "elapsed_seconds": r.get("elapsed_seconds"),
        "complete_dimensions": None,
        "not_assessable_dimensions": None,
    }
    dims = split_dimensions(raw) if style=="standardized" else None
    if style=="standardized":
        row["complete_dimensions"] = bool(dims)
        row["not_assessable_dimensions"] = (
            sum(evidence_status(x)=="not_assessable" for x in dims.values()) if dims else None
        )
        concepts = concept_mentions(" ".join(dims.values())) if dims else {}
    for c in CONCEPT_NAMES:
        row["concept_"+c] = concepts.get(c, "none")
        row["affirmed_"+c] = int(concepts.get(c)=="affirmed")
        row["mentioned_"+c] = int(concepts.get(c) in ("affirmed","tentative"))
    row["n_affirmed_concepts"] = sum(row["affirmed_"+c] for c in CONCEPT_NAMES)
    row["n_mentioned_concepts"] = sum(row["mentioned_"+c] for c in CONCEPT_NAMES)
    return row


def add_delta(df, metric, index_cols, outname):
    wide=df.pivot(index=index_cols,columns="condition",values=metric)
    for condition in CONDITIONS:
        if condition not in wide:
            wide[condition] = np.nan
    wide = wide[list(CONDITIONS)]
    wide[outname+"_fusion_minus_sat"] = wide["FUSION"]-wide["SAT"]
    wide[outname+"_fusion_minus_stv"] = wide["FUSION"]-wide["STV"]
    wide[outname+"_stv_minus_sat"] = wide["STV"]-wide["SAT"]
    return wide.reset_index()[index_cols + [c for c in wide if c.startswith(outname+"_")]]


def by_group(df, cols, value):
    out = df.groupby(cols, observed=True).agg(
        n=(value,"count"),mean=(value,"mean"),median=(value,"median"),sd=(value,"std")
    ).reset_index()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True,help="combined.jsonl from finished 8-GPU run")
    parser.add_argument("--sample",type=Path,required=True,help="SES sample CSV generated by audit script")
    parser.add_argument("--outdir",type=Path,required=True)
    parser.add_argument("--city",default="Boston city")
    args = parser.parse_args()
    sample = load_sample(args.sample,args.city)
    records, raw_states = load_inference(args.results)
    sample_lookup = dict(zip(sample.geoid,sample.income_quintile))
    metrics = []
    for (city,geoid,cond,style),r in records.items():
        if city==args.city and geoid in sample_lookup:
            metrics.append(text_row(city,geoid,cond,style,r))
    if not metrics:
        parser.error("No successful inference records matching sampled CBGs.")
    m = pd.DataFrame(metrics)
    expected = pd.MultiIndex.from_product(
        [sorted(sample.geoid), CONDITIONS, STYLES],names=["geoid","condition","prompt_type"])
    observed = m.set_index(["geoid","condition","prompt_type"])
    missing = expected.difference(observed.index)
    m = m.merge(sample[["geoid","income_quintile","median_household_income"]],
                on="geoid",validate="many_to_one")
    complete = m.groupby("geoid").agg(
        n_tasks=("condition","size"),
        n_standardized_complete=("complete_dimensions",lambda s: sum(x is True or x==True for x in s.dropna()))
    )
    complete_cbgs = complete.index[(complete.n_tasks==6)&(complete.n_standardized_complete==3)].tolist()
    mc = m[m.geoid.isin(complete_cbgs)].copy()
    print(f"Sample CBGs={len(sample)}; successful tasks={len(m)}/{len(sample)*6}; "
          f"six-task complete CBGs={len(complete_cbgs)}")
    if len(complete_cbgs)==0:
        print("WARNING: no fully paired six-task CBGs; paired analyses will be empty.")
    args.outdir.mkdir(parents=True,exist_ok=True)
    m.to_csv(args.outdir/"task_metrics.csv",index=False)
    pd.DataFrame(list(missing),columns=["geoid","condition","prompt_type"]).to_csv(
        args.outdir/"missing_tasks.csv",index=False)
    by_group(m,["income_quintile","condition","prompt_type"],"word_count").to_csv(
        args.outdir/"length_by_income.csv",index=False)
    for metric in ("word_count","n_affirmed_concepts","n_mentioned_concepts"):
        if not mc.empty:
            paired = add_delta(mc,metric,["geoid","income_quintile","prompt_type"],metric)
            paired.to_csv(args.outdir/f"paired_{metric}.csv",index=False)
            summary=paired.groupby(["income_quintile","prompt_type"],observed=True)[
                [c for c in paired if c.startswith(metric+"_")]].agg(["mean","median","count"])
            summary.to_csv(args.outdir/f"paired_{metric}_by_income.csv")
    concepts=[]
    for c in CONCEPT_NAMES:
        group=mc.groupby(["income_quintile","condition","prompt_type"],observed=True)
        for key,g in group:
            concepts.append(dict(zip(("income_quintile","condition","prompt_type"),key),
                                 concept=c,n_cbgs=len(g),
                                 affirmed_rate=float(g["affirmed_"+c].mean()),
                                 mentioned_rate=float(g["mentioned_"+c].mean())))
    pd.DataFrame(concepts,columns=["income_quintile","condition","prompt_type",
                                   "concept","n_cbgs","affirmed_rate","mentioned_rate"]).to_csv(
        args.outdir/"concepts_by_income.csv",index=False)
    # Exploratory SES gradients on complete-case CBGs only. Unit: CBG, not text sentences.
    gradient_rows=[]
    rng=np.random.default_rng(42)
    for (condition,style),sub in mc.groupby(["condition","prompt_type"],observed=True):
        q1=sub[sub.income_quintile==1]
        q5=sub[sub.income_quintile==5]
        for metric in ("word_count","n_mentioned_concepts",
                       "mentioned_trees","mentioned_green_space",
                       "mentioned_sports_fields","mentioned_playgrounds"):
            a=q1[metric].dropna().to_numpy(dtype=float)
            b=q5[metric].dropna().to_numpy(dtype=float)
            if not len(a) or not len(b):
                continue
            diff=float(b.mean()-a.mean())
            boots=np.array([rng.choice(b,len(b),replace=True).mean()-
                            rng.choice(a,len(a),replace=True).mean()
                            for _ in range(1000)])
            low,high=np.quantile(boots,[0.025,0.975])
            gradient_rows.append(dict(condition=condition,prompt_type=style,metric=metric,
                                      n_q1=len(a),n_q5=len(b),
                                      q1_mean=float(a.mean()),q5_mean=float(b.mean()),
                                      q5_minus_q1=diff,bootstrap_ci_low=float(low),
                                      bootstrap_ci_high=float(high)))
    pd.DataFrame(gradient_rows,columns=["condition","prompt_type","metric","n_q1","n_q5",
                                        "q1_mean","q5_mean","q5_minus_q1",
                                        "bootstrap_ci_low","bootstrap_ci_high"]).to_csv(
        args.outdir/"q5_minus_q1_exploratory.csv",index=False)
    modality_comparison=[]
    for style in STYLES:
        sub=mc[mc.prompt_type==style]
        if sub.empty: continue
        for c in CONCEPT_NAMES:
            wide=sub.pivot(index="geoid",columns="condition",values="mentioned_"+c)
            for source in ("SAT","STV"):
                # Lexical source-positive and fusion-negative; not image-grounded omission.
                eligible=wide[source].eq(1)
                n=int(eligible.sum())
                missing_fusion=int((eligible & wide["FUSION"].eq(0)).sum())
                modality_comparison.append(dict(
                    prompt_type=style,source=source,concept=c,
                    n_source_positive=n,n_unmatched_in_fusion=missing_fusion,
                    candidate_nonretention_rate=(missing_fusion/n if n else np.nan)))
    pd.DataFrame(modality_comparison).to_csv(args.outdir/"fusion_lexical_screen.csv",index=False)

    summary={
        "city":args.city,"sample_cbgs":len(sample),
        "expected_tasks":len(sample)*6,"successful_sample_tasks":len(m),
        "six_task_complete_cbgs":len(complete_cbgs),
        "complete_cbgs_by_quintile":{
            str(q):sum(sample_lookup[g]==q for g in complete_cbgs) for q in range(1,6)},
        "raw_record_status_counts":raw_states,
        "missing_task_count":len(missing),
        "warnings":[
            "All indicators are properties of generated LANGUAGE, not verified visual facts.",
            "Bootstrap intervals are descriptive, unadjusted, and not spatially independent or multiple-testing corrected.",
            "Concept extraction is exploratory and lexical; false positives/negation scope remain possible.",
            "No image-grounding reference, so lexical nonretention does not establish true omission.",
            "Within-city SES quintiles come from original sample; this is a balanced STRATIFIED sample, not the entire city.",
            "All modality contrasts use complete CBG cases only; selection/missingness must be reviewed.",
            "SAT and STV have unequal sampled image counts; interpret cross-modality contrasts cautiously.",
            "Do not interpret word count or textual concept mentions as measured environmental inequality.",
            "Income is an external ACS area variable, not a feature observable in images."
        ],
    }
    (args.outdir/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print("Saved CPU-only analysis:",args.outdir)


if __name__=="__main__":
    main()
