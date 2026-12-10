#!/usr/bin/env python3
"""Compare v1/v2 Fusion image citations and independent ML proxy evidence.

Print report to stdout; redirect to a .txt file on LUMI. No CSV outputs.
Per-CBG scoring uses max image-level positive-minus-negative cosine margin.
NOT classification accuracy; positive margin is NOT proof of a real feature.
"""
import argparse
import json
from collections import Counter,defaultdict
from pathlib import Path


def load_qwen(path):
    out={}
    for line in path.open(encoding="utf-8"):
        if not line.strip():continue
        row=json.loads(line)
        if row.get("status")=="ok":
            key=(str(row["geoid"]),row["condition"])
            if key in out:raise ValueError(f"{path}: duplicate success {key}")
            out[key]=row
    return out


def load_ml(path):
    out={}
    for line in path.open(encoding="utf-8"):
        if not line.strip():continue
        row=json.loads(line)
        key=(str(row["geoid"]),row["source"],row["image_label"])
        if key in out:raise ValueError(f"{path}: duplicate image {key}")
        out[key]=row
    return out


def assessments(row):
    return {entry["concept"]:entry for entry in row["structured"]["assessments"]}


def align(older,newer,ml):
    triples=[]
    for (geoid,condition),before in sorted(older.items()):
        if condition!="FUSION" or (geoid,"FUSION") not in newer:continue
        after=newer[geoid,"FUSION"]
        for field,idfield in (("sat_records","image_id"),("stv_records","view_id")):
            a=[str(r[idfield]) for r in before[field]]
            b=[str(r[idfield]) for r in after[field]]
            if a!=b:raise ValueError(f"Image sampling mismatch {geoid} {field}")
        for source,items in (("SAT",before["sat_records"]),("STV",before["stv_records"])):
            for idx,_ in enumerate(items,1):
                key=(geoid,source,f"{source}_{idx}")
                if key not in ml:raise ValueError(f"Missing ML record {key}")
        triples.append((geoid,before,after))
    if not triples:raise ValueError("No matching old/new Fusion CBGs")
    return triples


def max_margin(ml,geoid,source,concept):
    scores=[]
    for (g,s,label),row in ml.items():
        if g==geoid and s==source and concept in row["concept_scores"]:
            scores.append(row["concept_scores"][concept]["margin"])
    return max(scores) if scores else None


def percentile(values):
    if not values:return "n/a"
    values=sorted(values)
    mid=len(values)//2
    return f"{(values[mid-1]+values[mid])/2:.4f}" if len(values)%2==0 else f"{values[mid]:.4f}"


def run(oldpath,newpath,mlpath):
    old=load_qwen(oldpath);new=load_qwen(newpath);ml=load_ml(mlpath)
    paired=align(old,new,ml)
    print("INDEPENDENT VISUAL ML A/B REPORT")
    print(f"Paired CBGs: {len(paired)}; scored images: {len(ml)}")
    print("RemoteCLIP/CLIP positive-negative cosine margins are not calibrated probabilities.")
    print("A positive margin is only relative text-image preference; NOT proven image evidence.")
    for concept,source in (
        ("vacant_or_open_lot","SAT"),
        ("green_space","SAT"),
        ("tree_canopy","SAT"),
        ("facade_wear","STV"),
        ("visible_building_damage","STV"),
        ("visible_litter","STV"),
    ):
        scores=[];groups=defaultdict(list)
        for geoid,before,after in paired:
            margin=max_margin(ml,geoid,source,concept)
            if margin is None:continue
            scores.append(margin)
            a=assessments(before)[concept]
            b=assessments(after)[concept]
            groups[(a["status"],b["status"])].append(margin)
        print(f"\n{concept} ({source}): n={len(scores)}; "
              f"median max-image margin={percentile(scores)}")
        for (start,end),values in sorted(groups.items()):
            print(f"  {start:16s} -> {end:16s}: n={len(values):2d}, "
                  f"median_margin={percentile(values)}, "
                  f"margin>0={sum(v>0 for v in values)}/{len(values)}")
    print("\nImage citation checks, positive Fusion concepts only:")
    for version,i in (("old",1),("new",2)):
        positive=0;sat=0;stv=0;both=0;sat_usable=0
        for geo,a,b in paired:
            row=a if i==1 else b
            for concept,entry in assessments(row).items():
                if entry["status"]!="present":continue
                positive+=1
                ids=set(entry["image_ids"])
                s=any(x.startswith("SAT_") for x in ids)
                t=any(x.startswith("STV_") for x in ids)
                sat+=s;stv+=t;both+=s and t
                if s and max_margin(ml,geo,"SAT",concept) is not None:
                    sat_usable+=1
        print(f"  {version}: n_present={positive}, SAT cited={sat}, "
              f"STV cited={stv}, both={both}, "
              f"SAT citations with modeled concept={sat_usable}")
    print("\nSAT-positive vacant/open-lot cases (Qwen SAT v1):")
    candidates=[(g,a,b) for g,a,b in paired
                if old.get((g,"SAT")) is not None and
                assessments(old[g,"SAT"])["vacant_or_open_lot"]["status"]=="present"]
    for title,idx in (("Fusion-v1",1),("Fusion-v2",2)):
        counter=Counter(assessments(a if idx==1 else b)["vacant_or_open_lot"]["status"]
                        for _,a,b in candidates)
        print(f"  {title}: {dict(counter)}")
    for g,a,b in candidates:
        start=assessments(a)["vacant_or_open_lot"];end=assessments(b)["vacant_or_open_lot"]
        margin=max_margin(ml,g,"SAT","vacant_or_open_lot")
        print(f"  {g}: v1={start['status']:15s} -> v2={end['status']:15s}, "
              f"RemoteCLIP_SAT_max_margin={margin if margin is not None else 'n/a'}, "
              f"v2_image_ids={end['image_ids']}")
    print("\nLIMITATIONS: This cross-model audit is not visual ground truth.")
    print("Scores depend on model checkpoint, paired prompts, viewpoint, selected images, and concept definition.")
    print("Open lot model preferences cannot establish land-use, legal vacancy, or spatial co-registration.")
    print("Facade wear CLIP is a general-domain proxy, not a validated facade defect detector.")
    print("Do not report ROC/AUC/accuracy without independent labels.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--treatment",type=Path,required=True)
    parser.add_argument("--ml-jsonl",type=Path,required=True)
    args=parser.parse_args()
    run(args.baseline,args.treatment,args.ml_jsonl)


if __name__=="__main__":
    main()
