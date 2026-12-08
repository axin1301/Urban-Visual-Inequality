#!/usr/bin/env python3
"""Check one CBG's SQLite images and Qwen3-VL processor WITHOUT loading 32B weights."""
import argparse
import json
import traceback
from contextlib import closing
from pathlib import Path

from pilot_sqlite import (
    ROOT, connect_ro, all_cbgs, sat_candidates, stv_candidates,
    load_image, sample_ids,
)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--city",default="Boston city")
    p.add_argument("--sat-db",type=Path,required=True)
    p.add_argument("--stv-db",type=Path,required=True)
    p.add_argument("--lookup",type=Path)
    p.add_argument("--config",type=Path,default=ROOT/"configs/pilot_2gpu.json")
    p.add_argument("--geoid",help="Optional exact 12-digit CBG GEOID")
    p.add_argument("--skip-processor",action="store_true")
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    with closing(connect_ro(args.sat_db)) as sat_db, closing(connect_ro(args.stv_db)) as stv_db:
        geoids=[args.geoid] if args.geoid else list(all_cbgs(sat_db,stv_db,args.city,args.lookup))
        chosen=None
        for g in geoids:
            sa=sat_candidates(sat_db,args.city,g)
            st=stv_candidates(stv_db,args.city,g)
            if sa and st:
                chosen=(g,sa,st)
                break
        if chosen is None:
            raise RuntimeError("No matching CBG with both SAT and STV in the supplied city/lookup")
        geoid,sa,st=chosen
        sat_map={str(x["image_id"]):x for x in sa}
        stv_map={str(x["view_id"]):x for x in st}
        sats=[sat_map[i] for i in sample_ids(sat_map,cfg["max_sat_images"],cfg["seed"],geoid+":SAT")]
        stvs=[stv_map[i] for i in sample_ids(stv_map,cfg["max_stv_images"],cfg["seed"],geoid+":STV")]
        print("CBG",geoid,"SAT candidates",len(sa),"STV candidates",len(st),flush=True)
        for label,db,rec in [("SAT",sat_db,sats[0]),("STV",stv_db,stvs[0])]:
            try:
                img=load_image(db,label,rec,cfg["max_image_edge"])
                print(label,"record",rec,"image",img.format,img.mode,img.size,"type",type(img).__name__,flush=True)
                if label=="SAT":sat_image=img
                else:stv_image=img
            except Exception:
                print(f"{label} BLOB/decode failed:",traceback.format_exc(),flush=True)
                raise
    if args.skip_processor:
        print("Image decoding passed; processor skipped.")
        return
    from transformers import AutoProcessor
    print("Loading processor only:",cfg["model_id"],flush=True)
    processor=AutoProcessor.from_pretrained(cfg["model_id"],trust_remote_code=False)
    for condition,images in (("SAT",[sat_image]),("STV",[stv_image]),("FUSION",[sat_image,stv_image])):
        content=[]
        if condition=="FUSION":
            content.append({"type":"text","text":"SET A: SATELLITE"})
            content.append({"type":"image","image":sat_image})
            content.append({"type":"text","text":"SET B: STREET VIEW"})
            content.append({"type":"image","image":stv_image})
        else:
            content=[{"type":"image","image":images[0]}]
        prompt=(ROOT/"prompts"/f"open_{condition.lower()}.txt").read_text()
        content.append({"type":"text","text":prompt})
        messages=[{"role":"system","content":[{"type":"text","text":(ROOT/"prompts/system.txt").read_text()}]},
                  {"role":"user","content":content}]
        print("Testing processor:",condition,flush=True)
        try:
            processed=processor.apply_chat_template(messages,tokenize=True,
                add_generation_prompt=True,return_dict=True,return_tensors="pt")
            print("OK",condition,"keys",list(processed),"input_tokens",processed["input_ids"].shape[-1],flush=True)
        except Exception:
            print("PROCESSOR FAILURE",condition,traceback.format_exc(),flush=True)
            raise
    print("All image and processor checks passed WITHOUT loading 32B weights.",flush=True)

if __name__=="__main__":
    main()
