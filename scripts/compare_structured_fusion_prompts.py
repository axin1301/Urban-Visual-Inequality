#!/usr/bin/env python3
"""Print Fusion v1 vs prompt-v2 paired comparisons; NO CSV or other output files."""
import argparse
import json
from collections import Counter
from pathlib import Path

CONCEPTS = [
    "tree_canopy", "green_space", "parks_recreation", "sports_fields",
    "playgrounds", "community_gardens", "visible_litter", "graffiti",
    "visible_building_damage", "facade_wear", "vacant_or_open_lot",
    "parking_presence",
]


def read(path):
    all_records={}
    for n,line in enumerate(path.open(encoding="utf-8"),1):
        if not line.strip():continue
        row=json.loads(line)
        key=(str(row["geoid"]),row["condition"])
        if key in all_records and row.get("status")=="ok" and all_records[key].get("status")=="ok":
            raise ValueError(f"{path}:{n}: duplicate ok task {key}")
        if key not in all_records or row.get("status")=="ok":
            all_records[key]=row
    return all_records


def concepts(row):
    return {entry["concept"]:entry for entry in row["structured"]["assessments"]}


def imgs(a):
    s=[v for v in a.get("image_ids",[]) if v.startswith("SAT_")]
    t=[v for v in a.get("image_ids",[]) if v.startswith("STV_")]
    return bool(s),bool(t)


def print_counts(name,rows):
    c=Counter(row.get("status","<none>") for row in rows)
    print(f"{name}: {dict(c)}")


def compare(old,new):
    a=read(old);b=read(new)
    old_f={geoid:r for (geoid,cond),r in a.items() if cond=="FUSION"}
    new_f={geoid:r for (geoid,cond),r in b.items() if cond=="FUSION"}
    print_counts("old fusion",list(old_f.values()))
    print_counts("new fusion",list(new_f.values()))
    common=sorted(set(old_f)&set(new_f))
    ok=[g for g in common if old_f[g].get("status")=="ok"
        and new_f[g].get("status")=="ok"]
    print(f"Paired GEOIDs {len(ok)} / old={len(old_f)} new={len(new_f)}")
    if len(ok)!=len(common) or not ok:
        print("WARNING: incomplete pairs; do not infer batch improvement")
    mismatches=[]
    for g in ok:
        for field,idfield in (("sat_records","image_id"),("stv_records","view_id")):
            before=[str(x[idfield]) for x in old_f[g].get(field,[])]
            after=[str(x[idfield]) for x in new_f[g].get(field,[])]
            if before!=after:mismatches.append((g,field,before,after))
    if mismatches:
        print(f"WARNING: {len(mismatches)} image-set mismatches (first 3 shown)")
        for x in mismatches[:3]:print(" ",x)
        print("Image sets differ: these pairs are not a controlled prompt comparison.")
        return

    for version,mapping in (("old",old_f),("new",new_f)):
        positive=0;sat_ref=0;stv_ref=0;both_ref=0
        statuses=Counter()
        for g in ok:
            for assessment in concepts(mapping[g]).values():
                statuses[assessment["status"]]+=1
                if assessment["status"]=="present":
                    positive+=1
                    s,t=imgs(assessment)
                    sat_ref+=s
                    stv_ref+=t
                    both_ref+=int(s and t)
        print(f"\n{version} overall: status={dict(statuses)}")
        print(f"{version} present={positive}, SAT citation={sat_ref}, "
              f"STV citation={stv_ref}, both={both_ref}")
        if positive:
            print(f"{version} SAT-citation rate among present={sat_ref/positive:.1%}")
    print("\nConcept comparison: old_present / new_present / changed / new SAT-cited positive")
    for concept in CONCEPTS:
        left=[concepts(old_f[g])[concept] for g in ok]
        right=[concepts(new_f[g])[concept] for g in ok]
        pos_old=sum(x["status"]=="present" for x in left)
        pos_new=sum(x["status"]=="present" for x in right)
        changes=sum(x["status"]!=y["status"] for x,y in zip(left,right))
        sat_cited=sum(y["status"]=="present" and imgs(y)[0] for y in right)
        print(f"{concept:26s} {pos_old:2d} / {pos_new:2d} / {changes:2d} / {sat_cited:2d}")

    concept="vacant_or_open_lot"
    print("\nVacant/open lot: SAT present -> Fusion status")
    sat={g:r for (g,cond),r in a.items() if cond=="SAT" and r.get("status")=="ok"}
    candidates=[g for g in ok if g in sat and concepts(sat[g])[concept]["status"]=="present"]
    for title,mapping in (("old",old_f),("new",new_f)):
        transitions=Counter(concepts(mapping[g])[concept]["status"] for g in candidates)
        print(f"{title} SAT-present pairs={len(candidates)} -> {dict(transitions)}")
    print("\nPer-CBG changed vacant lot records:")
    for g in ok:
        x=concepts(old_f[g])[concept];y=concepts(new_f[g])[concept]
        if x["status"]!=y["status"] or imgs(x)!=imgs(y):
            print(f"  {g}: {x['status']} {x.get('image_ids',[])} -> "
                  f"{y['status']} {y.get('image_ids',[])}")
            print(f"    v2 evidence: {y.get('evidence','')}")
    print("\nInterpretation: increased SAT citations or alignment are NOT proof of "
          "correctness. Manually inspect the supporting image pixels and negatives.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--treatment",type=Path,required=True)
    args=parser.parse_args()
    compare(args.baseline,args.treatment)


if __name__=="__main__":
    main()
