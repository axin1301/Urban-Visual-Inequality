#!/usr/bin/env python3
"""Conservative, resumable text-to-text NLI audit for Boston SAT/STV -> FUSION.

No Qwen regeneration and no visual truth claims. Source claims and candidate
fusion clauses are split conservatively on clause boundaries. Scores are used
only after concept, scope and retrieval relevance guards.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from run_boston_nli_audit import (CONCEPTS, fusion_index, get_sentences,
                                  jaccard, label_indices, select_claims)
from analyze_cross_view_retention import concept_mentions

CLAUSE_SPLIT = re.compile(r"\s*[;]\s*|\s*,?\s+\b(?:but|whereas|although|however|while)\b\s*,?\s+", re.I)
SCOPE = re.compile(r"\b(?:public|private|dedicated|clearly|identifiable|confirmed|"
                   r"overall|most|some|few|minor|majority|locally|possibly|"
                   r"potentially|may|might|likely|appears?|suggests?)\b", re.I)
HEDGE = re.compile(r"\b(?:may|might|could|possibly|potentially|likely|perhaps|"
                   r"suggests?|appears?\s+to|park.like)\b", re.I)
GENERAL = {
    "parks": ("green_space", "grass_lawns"),
    "visible_building_damage": ("facade_wear",),
    "facade_wear": ("visible_building_damage",),
}
CONCEPT_COLUMNS = ["geoid", "income_quintile", "source", "prompt_type",
                   "concept", "source_polarity", "source_sentence"]


def split_clauses(sentence):
    chunks = [c.strip(" ,;:.") for c in CLAUSE_SPLIT.split(sentence or "")]
    return [c for c in chunks if len(c.split()) >= 3] or ([sentence] if sentence else [])


def source_atom(sentence, concept):
    clauses = split_clauses(sentence)
    candidates = [c for c in clauses if concept in concept_mentions(c)]
    # Do NOT take an unrelated clause as evidence about the concept.
    return min(candidates, key=len) if candidates else sentence


def candidate_clauses(sentences):
    out = []
    for s in sentences:
        for c in split_clauses(s):
            if c not in out:
                out.append(c)
    return out


def domain_relation(concept, sentence):
    found = concept_mentions(sentence)
    if concept in found:
        return "same_concept", found[concept]
    if any(c in found for c in GENERAL.get(concept, ())):
        return "related_concept", "unknown"
    return "unrelated", "unknown"


def guarded_label(rows, threshold=.8, similarity=.55):
    """Combine all top-k results. Entailment evidence takes priority over conflict.

    Unrelated or low-similarity candidates cannot establish contradiction.
    A negated/tentative/scope-sensitive statement receives uncertainty rather
    than an automatic contradiction label. No candidate => unknown.
    """
    if not rows:
        return "no_candidate", None
    eligible = [r for r in rows if r["relation"] != "unrelated"
                and r["retrieval_score"] >= similarity]
    if not eligible:
        return "insufficient_relevant_evidence", max(
            rows, key=lambda x:x["retrieval_score"])
    for label, direction in (
        ("mutual_entailment_candidate", "both"),
        ("source_entails_fusion_candidate", "forward"),
        ("fusion_entails_source_candidate", "backward")
    ):
        subset = []
        for r in eligible:
            f = r["s2f_entailment"] >= threshold
            b = r["f2s_entailment"] >= threshold
            if (direction == "both" and f and b or
                direction == "forward" and f and not b or
                direction == "backward" and b and not f):
                subset.append(r)
        if subset:
            return label, max(subset,key=lambda x:x["retrieval_score"])
    conflicts = [r for r in eligible
                 if r["relation"] == "same_concept" and
                 r["source_polarity"] == "affirmed" and
                 r["target_polarity"] in ("affirmed","negated") and
                 r["s2f_contradiction"] >= threshold and
                 r["f2s_contradiction"] >= threshold and
                 not SCOPE.search(r["atom"]) and
                 not SCOPE.search(r["fusion_clause"]) and
                 not HEDGE.search(r["fusion_clause"])]
    if conflicts:
        return "qualified_contradiction_candidate", max(
            conflicts,key=lambda x:x["retrieval_score"])
    return "uncertain", max(eligible,key=lambda x:x["retrieval_score"])


def load_model(model_id, revision, device):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision).to(device).eval()
    labels = label_indices(model.config.id2label)
    return tok, model, labels


def infer_pairs(tok,model,labels,inp,device,batch_size):
    import torch
    output=[]
    for start in range(0,len(inp),batch_size):
        batch=inp[start:start+batch_size]
        if not batch:continue
        premise,hypothesis=zip(*batch)
        tokens=tok(list(premise),list(hypothesis),padding=True,truncation=True,
                   max_length=384,return_tensors="pt").to(device)
        with torch.inference_mode():
            probs=torch.softmax(model(**tokens).logits,dim=-1).cpu().numpy()
        output.extend({k:float(v[labels[k]]) for k in labels} for v in probs)
    return output


def choose_candidates(atom,concept,fusion_clauses,retriever,cache,k):
    if not fusion_clauses:return []
    if retriever:
        query=retriever.encode([atom],normalize_embeddings=True,
                               show_progress_bar=False)[0]
        scores=(cache @ query).tolist()
    else:
        scores=[jaccard(atom,x) for x in fusion_clauses]
    rows=[]
    for i,clause in enumerate(fusion_clauses):
        relation,polarity=domain_relation(concept,clause)
        rows.append((i,float(scores[i]),relation,polarity))
    # Prefer domain-relevant clauses, but keep a deterministic backup if none.
    ordered=sorted(rows,key=lambda x:(x[2]=="unrelated",-x[1],x[0]))
    return ordered[:k]


def claim_id(row):
    fields = [str(row[x]) for x in CONCEPT_COLUMNS]
    return hashlib.sha256(json.dumps(fields,ensure_ascii=False).encode()).hexdigest()[:20]


def signatures(paths,config):
    return {"inputs":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "config":config}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--outdir",type=Path,required=True)
    p.add_argument("--model-id",default="cross-encoder/nli-MiniLM2-L6-H768")
    p.add_argument("--revision",default=None)
    p.add_argument("--retriever-model",default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--lexical-only",action="store_true")
    p.add_argument("--max-claims",type=int,default=200,help="0=all selected claims")
    p.add_argument("--top-k",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--device",default="cpu")
    p.add_argument("--threshold",type=float,default=.8)
    p.add_argument("--min-sim",type=float,default=.55)
    p.add_argument("--concepts",nargs="+",default=list(CONCEPTS))
    p.add_argument("--prepare-only",action="store_true")
    a=p.parse_args()
    if a.top_k<1 or a.max_claims<0 or a.batch_size<1 or not 0<=a.min_sim<=1:
        p.error("Invalid top-k, max-claims, batch size or min-sim")
    if not .5<a.threshold<=1:p.error("Threshold must be between .5 and 1")
    a.outdir.mkdir(parents=True,exist_ok=True)
    config={"model_id":a.model_id,"revision":a.revision,"retriever":a.retriever_model,
            "lexical_only":a.lexical_only,"max_claims":a.max_claims,
            "top_k":a.top_k,"threshold":a.threshold,"min_sim":a.min_sim,
            "concepts":a.concepts,"prepare_only":a.prepare_only}
    manifest=a.outdir/"audit_manifest.json"
    sig=signatures([a.pairs,a.results],config)
    if manifest.exists() and json.loads(manifest.read_text()) != sig:
        p.error("Different input/model/config in same outdir; use a new directory")
    manifest.write_text(json.dumps(sig,indent=2)+"\n")
    pairs=pd.read_csv(a.pairs,dtype={"geoid":str}).fillna(
        {"source_sentence":"","fusion_sentence":""})
    claims=select_claims(pairs[pairs.concept.isin(a.concepts)].copy(),a.max_claims)
    fusions=fusion_index(a.results)
    retriever=None
    if not a.lexical_only:
        from sentence_transformers import SentenceTransformer
        retriever=SentenceTransformer(a.retriever_model,device="cpu")
    model=tok=labels=None
    if not a.prepare_only:
        tok,model,labels=load_model(a.model_id,a.revision,a.device)
    output=a.outdir/"claim_audit.jsonl"
    completed={}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec=json.loads(line)
                completed[rec["claim_id"]]=rec
    prepared=0
    with output.open("a",encoding="utf-8") as handle:
        cache={}
        for i,row in claims.iterrows():
            cid=claim_id(row)
            if cid in completed:continue
            atom=source_atom(row.source_sentence,row.concept)
            index=(str(row.geoid),row.prompt_type)
            if index not in cache:
                sentences=fusions.get(index,[])
                clauses=candidate_clauses(sentences)
                vectors=(np.asarray(retriever.encode(
                    clauses,normalize_embeddings=True,show_progress_bar=False))
                    if retriever is not None and clauses else None)
                cache[index]=(clauses,vectors)
            clauses,vectors=cache[index]
            selected=choose_candidates(atom,row.concept,clauses,retriever,
                                       vectors,a.top_k)
            scored=[]
            inputs=[]
            for rank,(j,sim,relation,polarity) in enumerate(selected,1):
                rec=dict(rank=rank,atom=atom,fusion_clause=clauses[j],
                         retrieval_score=sim,relation=relation,
                         source_polarity=row.source_polarity,target_polarity=polarity)
                scored.append(rec)
                inputs.extend([(atom,clauses[j]),(clauses[j],atom)])
            if not a.prepare_only and inputs:
                probs=infer_pairs(tok,model,labels,inputs,a.device,a.batch_size)
                for j,rec in enumerate(scored):
                    rec.update({f"s2f_{k}":v for k,v in probs[2*j].items()})
                    rec.update({f"f2s_{k}":v for k,v in probs[2*j+1].items()})
                label,best=guarded_label(scored,a.threshold,a.min_sim)
            else:
                label,best=("prepared_only" if a.prepare_only else "no_candidate"),None
            rec={**{x:(int(row[x]) if x=="income_quintile" else str(row[x]))
                    for x in CONCEPT_COLUMNS},
                 "claim_id":cid,"source_atom":atom,"label":label,
                 "best_rank":best["rank"] if best else None,"candidates":scored}
            handle.write(json.dumps(rec,ensure_ascii=False)+"\n")
            handle.flush()
            prepared+=1
            if prepared%25==0:print(f"Completed new claims: {prepared}",flush=True)
    by_id={**completed}
    for line in output.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec=json.loads(line);by_id[rec["claim_id"]]=rec
    flat=[]
    for rec in by_id.values():
        for candidate in rec["candidates"]:
            flat.append({k:v for k,v in rec.items() if k!="candidates"}|candidate)
    selected=pd.DataFrame([{k:v for k,v in rec.items() if k!="candidates"}
                            for rec in by_id.values()])
    selected.to_csv(a.outdir/"claim_decisions.csv",index=False)
    pd.DataFrame(flat).to_csv(a.outdir/"candidate_nli_scores.csv",index=False)
    if not selected.empty:
        group=["geoid","income_quintile","source","prompt_type","concept"]
        flags=("mutual_entailment_candidate","source_entails_fusion_candidate",
               "fusion_entails_source_candidate")
        c=selected.assign(entail=selected.label.isin(flags).astype(int),
                          uncertain=selected.label.isin(
                              ["uncertain","insufficient_relevant_evidence"]).astype(int))
        cbg=c.groupby(group).agg(
            claims=("claim_id","size"),entail_rate=("entail","mean"),
            uncertain_rate=("uncertain","mean")).reset_index()
        cbg.to_csv(a.outdir/"cbg_nli_metrics.csv",index=False)
        cbg.groupby(["income_quintile","source","prompt_type","concept"]).agg(
            n_cbgs=("geoid","nunique"),mean_entail=("entail_rate","mean"),
            mean_uncertain=("uncertain_rate","mean")).reset_index().to_csv(
                a.outdir/"ses_nli_summary.csv",index=False)
    report={"selected_claims":len(claims),"completed_claims":len(selected),
            "new_claims":prepared,"labels":selected.label.value_counts().to_dict()
            if not selected.empty else {},
            "model_id":a.model_id if not a.prepare_only else None,
            "threshold":a.threshold,"min_similarity":a.min_sim,
            "notes":["NLI has no access to original images.",
                     "Clause extraction and NLI are imperfect; uncertain is not omission.",
                     "SES summaries are descriptive and source-mention conditioned.",
                     "Model scores are uncalibrated; do not treat as probabilities."]}
    (a.outdir/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
