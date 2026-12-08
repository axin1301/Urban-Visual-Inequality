#!/usr/bin/env python3
"""Merge independent worker JSONL files; retain last successful record per task."""
import argparse
import json
from pathlib import Path

def merge(inputs):
    seen={}
    owners={}
    for path in inputs:
        with path.open(encoding="utf-8") as fh:
            for n,line in enumerate(fh,1):
                if not line.strip(): continue
                try: rec=json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: invalid JSONL") from exc
                key=rec.get("key")
                if not key:
                    raise ValueError(f"{path}:{n}: missing key")
                # Cross-shard overlap indicates a faulty or inconsistent sharding run.
                if key in owners and owners[key]!=path:
                    raise ValueError(f"Task {key!r} occurs in multiple shards: {owners[key]} and {path}")
                owners[key]=path
                if key not in seen or rec.get("status")=="ok":
                    seen[key]=rec
    return [seen[k] for k in sorted(seen)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    output=args.out.resolve()
    sources=sorted({x.resolve() for x in args.inputs})
    if output in sources: p.error("Output must not be an input shard")
    if len(sources)!=len(args.inputs): p.error("Duplicate shard file paths")
    if not all(x.is_file() for x in sources): p.error("A shard file is missing")
    merged=merge(sources)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",encoding="utf-8") as fh:
        for rec in merged:
            fh.write(json.dumps(rec,ensure_ascii=False)+"\n")
    states={}
    for item in merged: states[item.get("status","unknown")]=states.get(item.get("status","unknown"),0)+1
    print(f"Merged {len(merged)} unique tasks across {len(sources)} workers: {states}")

if __name__=="__main__":main()
