#!/usr/bin/env python3
"""Select deterministic 4-per-quintile Boston structured prompt pilot from SES 300 sample."""
import argparse
from pathlib import Path
import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--per-quintile",type=int,default=4)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if args.per_quintile<1:parser.error("--per-quintile must be >=1")
    rows=pd.read_csv(args.sample,dtype={"geoid":str},encoding="utf-8-sig")
    if not {"geoid","income_quintile"}.issubset(rows.columns):
        parser.error("Expected geoid,income_quintile columns")
    if rows.geoid.duplicated().any():parser.error("Duplicate GEOIDs")
    if not rows.geoid.str.fullmatch(r"\d{12}").all():
        parser.error("Invalid GEOIDs")
    if set(pd.to_numeric(rows.income_quintile))!={1,2,3,4,5}:
        parser.error("Expected all five quintiles (1..5)")
    smallest=min(rows.groupby("income_quintile").size())
    if smallest<args.per_quintile:parser.error("Not enough CBGs in one quintile")
    pilot=(rows.groupby("income_quintile",group_keys=False)
           .apply(lambda grp:grp.sample(n=args.per_quintile,random_state=args.seed))
           .sort_values("geoid").reset_index(drop=True))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    pilot.to_csv(args.out,index=False)
    print(f"Saved {len(pilot)} CBGs, {args.per_quintile} per quintile: {args.out}")


if __name__=="__main__":main()
