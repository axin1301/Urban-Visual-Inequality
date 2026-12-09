#!/usr/bin/env python3
"""Exploratory sentence-level SAT/STV -> FUSION screening (NOT image grounding).
Requires pandas/numpy; optional sentence-transformers for sentence ranking.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cross_view_retention import concept_mentions

VIEWS=("SAT","STV","FUSION")
STYLES=("open","standardized")
GENERALIZATIONS={
    "parks":("green_space","grass_lawns"),
    "sports_fields":("green_space",),
    "running_tracks":("sports_fields",),
    "community_gardens":("green_space",),
    "trees":("green_space",),
    "grass_lawns":("green_space",),
}
HEAD=re.compile(r"^\s*[1-6][.)]\s*[^:\n]+:\s*")
SPLIT=re.compile(r"(?<=[.!?])\s+(?=[A-Z])|\n+")

def get_sentences(text):
    return [s for piece in SPLIT.split(text or "")
            if (s:=HEAD.sub("",piece.strip()).strip())]

def read_results(path):
    selected,states={},Counter()
    for number,line in enumerate(path.open(encoding="utf-8"),1):
        if not line.strip(): continue
        try: r=json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON") from exc
        states[r.get("status","unknown")]+=1
        if r.get("status")!="ok": continue
        key=(str(r.get("geoid")),r.get("condition"),r.get("prompt_type"))
        if key[1] in VIEWS and key[2] in STYLES:
            selected[key]=r  # latest successful
    return selected,dict(states)

def embed(model,texts):
    if model is None or not texts: return None
    return np.asarray(model.encode(texts,batch_size=32,
                    normalize_embeddings=True,show_progress_bar=False),dtype=float)

def choose(src, candidates, src_vector, candidate_vectors):
    if not candidates: return None,np.nan
    if src_vector is not None and candidate_vectors is not None:
        sims=candidate_vectors @ src_vector
        j=int(np.argmax(sims))
        return j,float(sims[j])
    # Deterministic heuristic fallback: only ranks display examples.
    a=set(re.findall(r"[a-z]{3,}",src.lower()))
    scores=[]
    for sentence in candidates:
        b=set(re.findall(r"[a-z]{3,}",sentence.lower()))
        scores.append(len(a&b)/max(1,len(a|b)))
    return int(np.argmax(scores)),np.nan

def compare_sentence(concept,source,fused,source_vector=None,fused_vectors=None):
    marks=[concept_mentions(x) for x in fused]
    same=[i for i,m in enumerate(marks) if m.get(concept) in ("affirmed","tentative")]
    negative=[i for i,m in enumerate(marks) if m.get(concept)=="negated"]
    broader=[i for i,m in enumerate(marks)
             if any(m.get(parent) in ("affirmed","tentative")
                    for parent in GENERALIZATIONS.get(concept,()))]
    if same: label,indices="same_concept_mentioned",same
    elif negative: label,indices="possible_polarity_conflict",negative
    elif broader: label,indices="possible_generalization",broader
    else: label,indices="no_concept_counterpart",list(range(len(fused)))
    subset=[fused[i] for i in indices]
    vectors=fused_vectors[indices] if fused_vectors is not None else None
    best,similarity=choose(source,subset,source_vector,vectors)
    return (label,subset[best] if best is not None else "",
            similarity,marks[indices[best]].get(concept,"none") if best is not None else "none")

def audit(results,sample,model=None):
    output=[]
    for row in sample.itertuples(index=False):
        geoid=str(row.geoid)
        for style in STYLES:
            fusion=results.get((geoid,"FUSION",style))
            if fusion is None: continue
            fusion_sentences=get_sentences(fusion.get("text",""))
            fv=embed(model,fusion_sentences)
            for view in ("SAT","STV"):
                original=results.get((geoid,view,style))
                if original is None: continue
                source_sentences=get_sentences(original.get("text",""))
                sv=embed(model,source_sentences)
                for i,source_sentence in enumerate(source_sentences):
                    for concept,polarity in concept_mentions(source_sentence).items():
                        if polarity not in ("affirmed","tentative"): continue
                        label,matched,similarity,target_pol=compare_sentence(
                            concept,source_sentence,fusion_sentences,
                            sv[i] if sv is not None else None,fv)
                        output.append(dict(
                            geoid=geoid,income_quintile=int(row.income_quintile),
                            prompt_type=style,source=view,concept=concept,
                            source_polarity=polarity,source_sentence=source_sentence,
                            fusion_sentence=matched,cosine_similarity=similarity,
                            fusion_polarity=target_pol,classification=label))
    cols=["geoid","income_quintile","prompt_type","source","concept","source_polarity",
          "source_sentence","fusion_sentence","cosine_similarity","fusion_polarity",
          "classification"]
    return pd.DataFrame(output,columns=cols)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--sample",type=Path,required=True)
    p.add_argument("--outdir",type=Path,required=True)
    p.add_argument("--encoder",default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--no-embeddings",action="store_true",
                   help="Deterministic concept/polarity screening without embedding model")
    args=p.parse_args()
    sample=pd.read_csv(args.sample,dtype={"geoid":str},encoding="utf-8-sig")
    if not {"geoid","income_quintile"}.issubset(sample.columns):
        p.error("Sample requires geoid and income_quintile")
    if sample.geoid.duplicated().any(): p.error("Duplicate sample GEOIDs")
    sample["income_quintile"]=pd.to_numeric(sample.income_quintile,errors="raise").astype(int)
    records,states=read_results(args.results)
    model=None
    if not args.no_embeddings:
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(args.encoder,device="cpu")
    matches=audit(records,sample,model)
    args.outdir.mkdir(parents=True,exist_ok=True)
    matches.to_csv(args.outdir/"sentence_pairs.csv",index=False)
    groups=["income_quintile","source","prompt_type","concept","classification"]
    counts=(matches.groupby(groups,observed=True).agg(
        n_sentences=("geoid","size"),n_cbgs=("geoid","nunique")).reset_index()
        if not matches.empty else pd.DataFrame(columns=groups+["n_sentences","n_cbgs"]))
    counts.to_csv(args.outdir/"transition_counts.csv",index=False)
    if not matches.empty:
        group=["income_quintile","geoid","source","prompt_type","concept"]
        # One CBG is the statistical unit: avoid pretending several sentences are independent.
        by_cbg=matches.groupby(group,observed=True).agg(
            any_same=("classification",lambda s:int((s=="same_concept_mentioned").any())),
            any_generalized=("classification",lambda s:int((s=="possible_generalization").any())),
            any_conflict=("classification",lambda s:int((s=="possible_polarity_conflict").any()))
        ).reset_index()
        rates=by_cbg.groupby(["income_quintile","source","prompt_type","concept"],
                               observed=True).agg(
            n_source_positive_cbgs=("geoid","nunique"),
            same_concept_rate=("any_same","mean"),
            possible_generalization_rate=("any_generalized","mean"),
            possible_conflict_rate=("any_conflict","mean")).reset_index()
    else:
        rates=pd.DataFrame(columns=["income_quintile","source","prompt_type","concept",
                                     "n_source_positive_cbgs","same_concept_rate",
                                     "possible_generalization_rate","possible_conflict_rate"])
    rates.to_csv(args.outdir/"transition_rates_by_ses.csv",index=False)
    expected=len(sample)*6
    actual=sum((g,v,prompt) in records for g in sample.geoid
               for v in VIEWS for prompt in STYLES)
    report=dict(sample_cbgs=len(sample),expected_tasks=expected,
                successful_matched_tasks=actual,
                source_sentence_concept_mentions=len(matches),
                raw_status_counts=states,
                embedding_model=args.encoder if model is not None else None,
                classifications=matches.classification.value_counts().to_dict(),
                warnings=[
                   "TEXT-to-TEXT only. No verification against original images.",
                   "Same concept mentioned is topical overlap, not factual entailment.",
                   "Possible generalization uses explicit concept-family mapping.",
                   "Negation scope and open-prompt sentence splitting are heuristic.",
                   "Cosine similarity ranks candidates, not an entailment probability.",
                   "Rates use source-positive CBGs only; group denominators vary.",
                   "Original single-view statements may be inaccurate or hallucinated."])
    (args.outdir/"summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print("Saved",args.outdir)

if __name__=="__main__":
    main()
