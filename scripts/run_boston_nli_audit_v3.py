#!/usr/bin/env python3
"""V3 two-stage, scope-sensitive, resumable NLI audit of existing Boston texts.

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

NEGATIVE = re.compile(r"\b(?:no|not|without|neither|lack(?:s|ing)?|absen(?:t|ce)|"
                      r"cannot|can't|none)\b", re.I)
CONTRAST = re.compile(r"\b(?:but|although|however|while|whereas|only)\b", re.I)
PREFIX = re.compile(r"^\s*(?:[1-6][.)]\s*)?(?:Vegetation|Built form|Building condition|"
                    r"Outdoor amenities|Visible deterioration|Variation across images)\s*:\s*", re.I)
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
    """Keep lexical source-to-atom provenance and flag uncertain negation scope.

    This is clause chunking, NOT true atomic proposition extraction.
    We deliberately abstain when a negation lives in discarded context.
    """
    clean=PREFIX.sub("",sentence or "")
    chunks=split_clauses(clean)
    relevant=[(i,c) for i,c in enumerate(chunks) if concept in concept_mentions(c)]
    if not relevant:
        return clean, "concept_not_located_in_chunk"
    index,atom=min(relevant,key=lambda pair:len(pair[1]))
    discarded=" ".join(c for i,c in enumerate(chunks) if i!=index)
    if NEGATIVE.search(discarded) and (
            CONTRAST.search(clean) or NEGATIVE.search(atom)):
        return atom, "mixed_polarity_scope"
    if NEGATIVE.search(atom) and not NEGATIVE.search(clean[:clean.find(atom)]):
        return atom, "negative_atom"
    if NEGATIVE.search(atom):
        return atom, "negative_atom"
    if len(chunks)>1 and CONTRAST.search(clean):
        return atom, "contrastive_context"
    return atom, "clean"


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


def guarded_label(rows, threshold=.8, similarity=.55, atom_scope="clean"):
    """Two-stage evidence audit: retrieval coverage then qualified NLI relation.

    Explicit same-concept candidates are eligible regardless of embedding score:
    embedding thresholds must not erase a grounded *textual* concept match.
    Low-similarity related-concept candidates are still screened out.
    Contradiction only after both NLI directions agree with exact domain.
    """
    if atom_scope in ("mixed_polarity_scope", "negative_atom",
                      "concept_not_located_in_chunk"):
        return "scope_ambiguous", None
    if not rows:
        return "no_candidate", None
    relevant=[r for r in rows if r["relation"]=="same_concept" or
              (r["relation"]=="related_concept" and
               r["retrieval_score"]>=similarity)]
    if not relevant:
        return "insufficient_relevant_evidence", max(
            rows,key=lambda x:x["retrieval_score"])
    if atom_scope=="contrastive_context":
        # Contrastive context can constrain the proposition in ways this
        # heuristic atomizer does not preserve. Exclude from strong labels.
        return "scope_ambiguous", max(relevant,key=lambda x:x["retrieval_score"])
    # Determine consistency using ALL eligible candidates, not a contradictory
    # sentence selected by highest label priority.
    entail=[]
    for r in relevant:
        f=r["s2f_entailment"]>=threshold
        b=r["f2s_entailment"]>=threshold
        if f or b:
            label=("mutual_entailment_candidate" if f and b else
                   "source_entails_fusion_candidate" if f else
                   "fusion_entails_source_candidate")
            entail.append((r,label))
    if entail:
        # Prefer mutual entailment, then support strength; contradictions
        # in another sentence cannot override a supported claim.
        best,label=max(entail,key=lambda t:(
            t[1]=="mutual_entailment_candidate",
            max(t[0]["s2f_entailment"],t[0]["f2s_entailment"]),
            t[0]["retrieval_score"]))
        return label,best
    conflicts=[r for r in relevant if
               r["relation"]=="same_concept" and
               r["retrieval_score"]>=similarity and
               r["source_polarity"]=="affirmed" and
               r["target_polarity"] in ("affirmed","negated") and
               r["s2f_contradiction"]>=threshold and
               r["f2s_contradiction"]>=threshold and
               not SCOPE.search(r["atom"]) and
               not SCOPE.search(r["fusion_clause"]) and
               not HEDGE.search(r["fusion_clause"])]
    if conflicts:
        return "qualified_contradiction_candidate",max(
            conflicts,key=lambda x:x["retrieval_score"])
    return "semantic_relation_uncertain",max(
        relevant,key=lambda x:x["retrieval_score"])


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
    # Preserve both same-concept candidates AND semantically close candidates:
    # selecting only same-topic clauses can hide true cross-concept paraphrases.
    # Reserve one slot for the highest embedding candidate when available.
    same=sorted((r for r in rows if r[2]=="same_concept"),
                key=lambda x:(-x[1],x[0]))
    broad=sorted((r for r in rows if r[2]=="related_concept"),
                 key=lambda x:(-x[1],x[0]))
    similar=sorted(rows,key=lambda x:(-x[1],x[0]))
    selected=[]
    # Reserve one semantic-nearest candidate, then allocate remaining slots
    # to exact/related concepts, with semantic backups if still available.
    if similar:
        selected.append(similar[0])
    for pool in (same,broad,similar):
        for r in pool:
            if r not in selected and len(selected)<k:
                selected.append(r)
        if len(selected)>=k:break
    return selected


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
    p.add_argument("--resume",action="store_true",default=True,help="Resume verified existing JSONL")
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
    if claims.empty:p.error("No source claims selected")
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
        # Fail explicitly on an incomplete tail instead of silently counting
        # corrupted records. A user can remove the last truncated line.
        for line_number,line in enumerate(output.read_text(encoding="utf-8").splitlines(),1):
            if line.strip():
                try:rec=json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{output}:{line_number}: corrupt JSONL, repair tail before resume") from exc
                completed[rec["claim_id"]]=rec
    prepared=0
    with output.open("a",encoding="utf-8") as handle:
        cache={}
        for i,row in claims.iterrows():
            cid=claim_id(row)
            if cid in completed:continue
            atom,atom_scope=source_atom(row.source_sentence,row.concept)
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
                         source_polarity=row.source_polarity,target_polarity=polarity,
                         atom_scope=atom_scope)
                scored.append(rec)
                inputs.extend([(atom,clauses[j]),(clauses[j],atom)])
            if not a.prepare_only and inputs:
                probs=infer_pairs(tok,model,labels,inputs,a.device,a.batch_size)
                for j,rec in enumerate(scored):
                    rec.update({f"s2f_{k}":v for k,v in probs[2*j].items()})
                    rec.update({f"f2s_{k}":v for k,v in probs[2*j+1].items()})
                label,best=guarded_label(scored,a.threshold,a.min_sim,atom_scope)
            else:
                label,best=("prepared_only" if a.prepare_only else "no_candidate"),None
            rec={**{x:(int(row[x]) if x=="income_quintile" else str(row[x]))
                    for x in CONCEPT_COLUMNS},
                 "claim_id":cid,"source_atom":atom,"atom_scope":atom_scope,
                 "retrieval_stage":("same_concept_candidates" if any(x["relation"]=="same_concept" for x in scored)
                                    else "related_concept_candidates" if any(x["relation"]=="related_concept" for x in scored)
                                    else "semantic_only_candidates" if scored else "no_candidate"),
                 "n_retrieved":len(scored),
                 "best_retrieval_score":max((x["retrieval_score"] for x in scored),default=None),
                 "label":label,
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
    # Reject stale records from a different claim set even in a legacy directory.
    expected_ids={claim_id(row) for _,row in claims.iterrows()}
    if not set(selected.claim_id).issubset(expected_ids):
        raise ValueError("JSONL contains claim IDs absent from selected input")
    selected.to_csv(a.outdir/"claim_decisions.csv",index=False)
    pd.DataFrame(flat).to_csv(a.outdir/"candidate_nli_scores.csv",index=False)
    if not selected.empty:
        group=["geoid","income_quintile","source","prompt_type","concept"]
        flags=("mutual_entailment_candidate","source_entails_fusion_candidate",
               "fusion_entails_source_candidate")
        c=selected.assign(
            entail=selected.label.isin(flags).astype(int),
            retrieved=selected.retrieval_stage.isin(
                ["same_concept_candidates","related_concept_candidates"]).astype(int),
            semantic_uncertain=selected.label.eq("semantic_relation_uncertain").astype(int),
            scope_ambiguous=selected.label.eq("scope_ambiguous").astype(int))
        cbg=c.groupby(group).agg(
            claims=("claim_id","size"),
            retrieval_coverage=("retrieved","mean"),
            entail_rate_all=("entail","mean"),
            semantic_uncertain_rate=("semantic_uncertain","mean"),
            scope_ambiguous_rate=("scope_ambiguous","mean")).reset_index()
        cbg["entail_given_retrieved"] = (
            cbg["entail_rate_all"]/cbg["retrieval_coverage"].replace(0,np.nan))
        cbg["n_retrieved_claims"] = (
            cbg["claims"]*cbg["retrieval_coverage"]).round().astype(int)
        cbg.to_csv(a.outdir/"cbg_nli_metrics.csv",index=False)
        cbg.groupby(["income_quintile","source","prompt_type","concept"]).agg(
            n_cbgs=("geoid","nunique"),
            mean_retrieval_coverage=("retrieval_coverage","mean"),
            mean_entail_all=("entail_rate_all","mean"),
            mean_entail_given_retrieved=("entail_given_retrieved","mean"),
            mean_semantic_uncertain=("semantic_uncertain_rate","mean"),
            mean_scope_ambiguous=("scope_ambiguous_rate","mean")).reset_index().to_csv(
                a.outdir/"ses_nli_summary.csv",index=False)
    report={"selected_claims":len(claims),"completed_claims":len(selected),
            "new_claims":prepared,"labels":selected.label.value_counts().to_dict()
            if not selected.empty else {},
            "model_id":a.model_id if not a.prepare_only else None,
            "retrieval_stages":selected.retrieval_stage.value_counts().to_dict()
                 if not selected.empty else {},
            "atom_scopes":selected.atom_scope.value_counts().to_dict()
                 if not selected.empty else {},
            "threshold":a.threshold,"min_similarity":a.min_sim,
            "notes":["NLI has no access to original images.",
                     "Clause extraction is a heuristic; scope_ambiguous is a safety abstention.",
                     "Retrieval and NLI success are reported separately; absence of evidence is not omission.",
                     "SES summaries are descriptive and source-mention conditioned.",
                     "Model scores are uncalibrated; do not treat as probabilities."]}
    (a.outdir/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
