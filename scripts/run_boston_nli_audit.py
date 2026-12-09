#!/usr/bin/env python3
"""Bidirectional NLI audit of existing SAT/STV -> FUSION text; NOT image grounding.

--pairs sentence_pairs.csv --results combined.jsonl --outdir ... --max-claims 200
Requires pandas, numpy, torch, transformers and sentence-transformers for full
Fusion top-k retrieval; use --lexical-only to avoid embedding retrieval.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

CONCEPTS=("parks","green_space","visible_building_damage","facade_wear","visible_litter")
SPLIT=re.compile(r"(?<=[.!?])\s+(?=[A-Z])|\n+")
HEAD=re.compile(r"^\s*[1-6][.)]\s*[^:\n]+:\s*")
WORDS=re.compile(r"[a-z]{3,}")

def get_sentences(text):
    return [s for piece in SPLIT.split(text or "")
            if (s:=HEAD.sub("",piece.strip()).strip())]

def jaccard(a,b):
    a=set(WORDS.findall(a.lower()))
    b=set(WORDS.findall(b.lower()))
    return len(a&b)/max(1,len(a|b))

def fusion_index(path):
    out={}
    with path.open(encoding="utf-8") as fh:
        for i,line in enumerate(fh,1):
            if not line.strip():continue
            try:r=json.loads(line)
            except ValueError as exc:raise ValueError(f"{path}:{i} invalid JSONL") from exc
            if r.get("status")=="ok" and r.get("condition")=="FUSION":
                out[(str(r["geoid"]),r["prompt_type"])]=get_sentences(r.get("text",""))
    return out

def select_claims(pairs,maximum):
    key=["geoid","income_quintile","source","prompt_type",
         "concept","source_polarity","source_sentence"]
    if not set(key).issubset(pairs):
        raise ValueError(f"Missing columns: {sorted(set(key)-set(pairs))}")
    d=pairs.drop_duplicates(key).copy()
    d["_hash"]=[hashlib.sha256("|".join(map(str,row)).encode()).hexdigest()
                for row in d[key].itertuples(index=False,name=None)]
    d=d.sort_values(["concept","income_quintile","_hash"])
    if not maximum:return d.drop(columns="_hash").reset_index(drop=True)
    groups=[g.to_dict("records") for _,g in d.groupby(["concept","income_quintile"],sort=True)]
    picked=[]
    for i in range(max(map(len,groups))):
        for g in groups:
            if i<len(g) and len(picked)<maximum:picked.append(g[i])
        if len(picked)==maximum:break
    return pd.DataFrame(picked).drop(columns="_hash").reset_index(drop=True)

def build_candidates(claims,original,full=None,k=3,retriever=None):
    columns=["geoid","income_quintile","source","prompt_type",
             "concept","source_polarity","source_sentence"]
    selected=[]
    cache={}
    for i,row in claims.iterrows():
        if full is not None:
            texts=full.get((str(row.geoid),row.prompt_type),[])
        else:
            group=original[(original.geoid==row.geoid)&
                  (original.source==row.source)&
                  (original.prompt_type==row.prompt_type)&
                  (original.concept==row.concept)&
                  (original.source_sentence==row.source_sentence)]
            texts=[s for s in group.fusion_sentence.dropna().unique() if str(s).strip()]
        if not texts:
            selected.append({**{x:row[x] for x in columns},
                             "claim_id":i,"rank":0,"fusion_sentence":"",
                             "retrieval_score":np.nan,"retrieval_method":"missing"})
            continue
        if full is not None and retriever is not None:
            index=(str(row.geoid),row.prompt_type)
            if index not in cache:
                cache[index]=retriever.encode(texts,normalize_embeddings=True,
                                              show_progress_bar=False)
            query=retriever.encode([row.source_sentence],normalize_embeddings=True,
                                   show_progress_bar=False)[0]
            scores=(np.asarray(cache[index]) @ query).tolist()
            method="minilm_cosine"
        else:
            scores=[jaccard(row.source_sentence,x) for x in texts]
            method="jaccard"
        ranked=sorted(range(len(texts)),key=lambda j:(-scores[j],j))[:k]
        for pos,j in enumerate(ranked,1):
            selected.append({**{x:row[x] for x in columns},
                             "claim_id":i,"rank":pos,"fusion_sentence":texts[j],
                             "retrieval_score":float(scores[j]),
                             "retrieval_method":method})
    return pd.DataFrame(selected)

def label_indices(id2label):
    d={}
    for i,s in id2label.items():
        name=str(s).lower()
        if "contradict" in name:name="contradiction"
        elif "entail" in name:name="entailment"
        elif "neutral" in name:name="neutral"
        else:raise ValueError(f"Unknown NLI label {s}; refuse to guess label order")
        if name in d:raise ValueError("Duplicate label")
        d[name]=int(i)
    if set(d)!={"entailment","neutral","contradiction"}:
        raise ValueError(f"Need 3 labels, got {d}")
    return d

def score_pairs(inputs,model_id,revision,device,batch_size):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision)
    model=AutoModelForSequenceClassification.from_pretrained(
        model_id,revision=revision).to(device).eval()
    indices=label_indices(model.config.id2label)
    results=[]
    for i in range(0,len(inputs),batch_size):
        batch=inputs[i:i+batch_size]
        if not batch:continue
        left,right=zip(*batch)
        tokens=tok(list(left),list(right),padding=True,truncation=True,
                   max_length=384,return_tensors="pt").to(device)
        with torch.inference_mode():
            probs=torch.softmax(model(**tokens).logits,dim=-1).cpu().numpy()
        results.extend({name:float(p[idx]) for name,idx in indices.items()} for p in probs)
    return results,indices

def classify(forward,backward,polarity,t=.8):
    if max(forward["contradiction"],backward["contradiction"])>=t:
        return "possible_contradiction"
    f=forward["entailment"]>=t
    b=backward["entailment"]>=t
    if f and b:return "mutual_entailment_candidate"
    if f:return "source_entails_fusion_candidate"
    if b:return "fusion_entails_source_candidate"
    if polarity=="tentative":return "unresolved_tentative"
    return "unresolved"

def score_and_aggregate(candidates,raw,threshold):
    valid=candidates[candidates["rank"]>0]
    if len(raw)!=len(valid)*2:raise ValueError("Wrong number of NLI results")
    scores=[]
    valid_by_index={idx:i for i,idx in enumerate(valid.index)}
    for idx,row in candidates.iterrows():
        if idx in valid_by_index:
            i=valid_by_index[idx]
            f,b=raw[2*i],raw[2*i+1]
            record={**row.to_dict(),**{"source_to_fusion_"+k:v for k,v in f.items()},
                    **{"fusion_to_source_"+k:v for k,v in b.items()}}
            record["nli_label"]=classify(f,b,row.source_polarity,threshold)
        else:
            record={**row.to_dict(),"nli_label":"no_candidate"}
        scores.append(record)
    scored=pd.DataFrame(scores)
    preference={"mutual_entailment_candidate":5,"source_entails_fusion_candidate":4,
                "fusion_entails_source_candidate":3,"possible_contradiction":2,
                "unresolved_tentative":1,"unresolved":0,"no_candidate":-1}
    selected=(scored.assign(_priority=scored.nli_label.map(preference))
              .sort_values(["claim_id","_priority","rank"],ascending=[True,False,True])
              .drop_duplicates("claim_id").drop(columns="_priority"))
    return scored,selected

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--results",type=Path,help="Full combined.jsonl, for retrieval from all Fusion sentences")
    p.add_argument("--outdir",type=Path,required=True)
    p.add_argument("--concepts",nargs="+",default=list(CONCEPTS))
    p.add_argument("--max-claims",type=int,default=200,help="0=all; default balanced 200-claim pilot")
    p.add_argument("--top-k",type=int,default=3)
    p.add_argument("--model-id",default="cross-encoder/nli-MiniLM2-L6-H768")
    p.add_argument("--revision",default=None)
    p.add_argument("--retriever-model",default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--lexical-only",action="store_true")
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--threshold",type=float,default=.8)
    p.add_argument("--prepare-only",action="store_true")
    a=p.parse_args()
    if a.top_k<1 or a.max_claims<0 or a.batch_size<1 or not .5<a.threshold<=1:
        p.error("Invalid top-k, max-claims, batch-size, or threshold")
    original=pd.read_csv(a.pairs,dtype={"geoid":str}).fillna(
        {"source_sentence":"","fusion_sentence":""})
    filtered=original[original.concept.isin(a.concepts)].copy()
    if filtered.empty:p.error("No rows matching selected concepts")
    claims=select_claims(filtered,a.max_claims)
    fusions=fusion_index(a.results) if a.results else None
    retriever=None
    if fusions is not None and not a.lexical_only:
        from sentence_transformers import SentenceTransformer
        retriever=SentenceTransformer(a.retriever_model,device="cpu")
    cand=build_candidates(claims,filtered,fusions,a.top_k,retriever)
    a.outdir.mkdir(parents=True,exist_ok=True)
    cand.to_csv(a.outdir/"nli_candidates.csv",index=False)
    report={
        "n_claims":cand.claim_id.nunique(),
        "candidate_pairs":int((cand["rank"]>0).sum()),
        "retrieval":"full_fusion_topk" if fusions is not None else "prior_single_pair",
        "retriever":a.retriever_model if retriever is not None else "jaccard",
        "warnings":[
            "All NLI claims originate from model texts, not verified image evidence.",
            "Neutral and no match do NOT prove information is absent.",
            "NLI softmax values are uncalibrated model scores.",
            "Candidate ranking/top-k can miss paraphrases or dispersed evidence.",
            "Sentence-level facts are dependent within CBG; no sentence-level SES p-values."
        ]}
    if not a.prepare_only:
        valid=cand[cand["rank"]>0]
        inputs=[]
        for r in valid.itertuples():
            inputs.extend([(r.source_sentence,r.fusion_sentence),
                           (r.fusion_sentence,r.source_sentence)])
        raw,idx=score_pairs(inputs,a.model_id,a.revision,a.device,a.batch_size)
        scored,selected=score_and_aggregate(cand,raw,a.threshold)
        scored.to_csv(a.outdir/"nli_pair_scores.csv",index=False)
        selected.to_csv(a.outdir/"nli_claim_results.csv",index=False)
        group=["geoid","income_quintile","source","prompt_type","concept"]
        flags=["mutual_entailment_candidate","source_entails_fusion_candidate",
               "fusion_entails_source_candidate"]
        c=selected.assign(
            any_entail=selected.nli_label.isin(flags).astype(int),
            mutual=selected.nli_label.eq(flags[0]).astype(int))
        cbg=c.groupby(group,observed=True).agg(
            claims=("claim_id","size"),any_entail_rate=("any_entail","mean"),
            mutual_rate=("mutual","mean")).reset_index()
        cbg.to_csv(a.outdir/"nli_cbg_metrics.csv",index=False)
        (cbg.groupby(["income_quintile","source","prompt_type","concept"],observed=True)
            .agg(n_cbgs=("geoid","nunique"),mean_any_entail=("any_entail_rate","mean"),
                 mean_mutual=("mutual_rate","mean")).reset_index()
            .to_csv(a.outdir/"nli_by_ses.csv",index=False))
        report.update(model_id=a.model_id,revision=a.revision,label_indices=idx,
                      threshold=a.threshold,labels=selected.nli_label.value_counts().to_dict())
    (a.outdir/"summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
