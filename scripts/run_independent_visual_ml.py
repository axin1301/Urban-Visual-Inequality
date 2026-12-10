#!/usr/bin/env python3
"""Independent image-text ML proxy scores for Boston Qwen structured pilot.

SAT: official RemoteCLIP OpenCLIP weights. STV: pretrained CLIP via transformers.
Optional Grounding DINO detections for objects (not facade wear/open-lot ground truth).
Reads exact image identifiers from Qwen pilot JSONL; no CSV; resumable JSONL.
Scores are paired-prompt relative similarities, NEVER calibrated probabilities.
"""
import argparse
import hashlib
import json
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from pilot_sqlite import connect_ro, load_image

PROMPTS={
    "SAT":{
        "tree_canopy":("an aerial image with substantial tree crowns and canopy",
                       "an aerial image with little or no tree canopy"),
        "green_space":("an aerial image with visible green vegetation and grass",
                       "an aerial image dominated by nonvegetated paved surfaces and roofs"),
        "parks_recreation":("an aerial image of a clear recreation park with paths or amenities",
                            "an aerial image without an identifiable recreational park"),
        "sports_fields":("an aerial image with a clearly marked sports field or playing court",
                         "an aerial image with no identifiable sports field"),
        "vacant_or_open_lot":("an aerial image with bare open undeveloped lots or exposed earth",
                              "an aerial image with buildings and developed parcels, not bare open lots"),
        "parking_presence":("an aerial image with paved parking spaces and rows of parked cars",
                            "an aerial image without a distinguishable surface parking area"),
    },
    "STV":{
        "tree_canopy":("a street photograph showing many tree crowns",
                       "a street photograph with few or no trees"),
        "green_space":("a street photograph showing lawns or planted greenery",
                       "a street photograph with little or no visible vegetation"),
        "parks_recreation":("a street photograph with an identifiable public recreation park",
                            "a street photograph showing no identifiable recreation park"),
        "sports_fields":("a street photograph of an athletic sports field or court",
                         "a street photograph with no sports field or court"),
        "playgrounds":("a street photograph containing playground equipment",
                       "a street photograph without playground equipment"),
        "community_gardens":("a street photograph of cultivated garden beds",
                             "a street photograph without cultivated garden beds"),
        "visible_litter":("a street photograph containing scattered litter or dumped rubbish",
                          "a street photograph of clean ground without visible rubbish"),
        "graffiti":("a street photograph showing obvious graffiti tags on a wall",
                    "a street photograph with no visible graffiti tags"),
        "visible_building_damage":("a street photograph of a broken damaged building facade",
                                   "a street photograph of an intact building exterior"),
        "facade_wear":("a street photograph of peeling paint or cracked weathered facade",
                       "a street photograph of well maintained intact facade surfaces"),
        "vacant_or_open_lot":("a street photograph of an open undeveloped empty parcel",
                              "a street photograph of a developed occupied parcel"),
        "parking_presence":("a street photograph of a surface parking lot",
                            "a street photograph with no visible parking lot"),
    },
}
OBJECTS={
    "STV":{
        "visible_litter":"trash . garbage bags . litter .",
        "graffiti":"graffiti . spray painted tagging .",
        "playgrounds":"playground equipment . swings . slides .",
        "sports_fields":"basketball court . football field . sports ground .",
    }
}


def read_baseline(path):
    selected={}
    for line in path.open(encoding="utf-8"):
        if not line.strip():continue
        row=json.loads(line)
        if row.get("status")!="ok":continue
        geoid=str(row["geoid"])
        if geoid not in selected: selected[geoid]=row
        if row["condition"]=="FUSION":selected[geoid]=row
    selected={g:r for g,r in selected.items() if r.get("condition")=="FUSION"}
    if not selected:raise ValueError("No complete FUSION records in baseline")
    return selected


def make_signature(path,params):
    return {"baseline_hash":hashlib.sha256(path.read_bytes()).hexdigest(),
            "params":params}


def read_progress(path):
    completed={}
    if not path.exists():return completed
    for line_number,line in enumerate(path.open(encoding="utf-8"),1):
        if line.strip():
            try:record=json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL; repair truncated tail") from exc
            key=(record["geoid"],record["source"],record["image_id"])
            if key in completed:raise ValueError(f"Duplicate checkpoint {key}")
            completed[key]=record
    return completed


def remoteclip(device,checkpoint,architecture):
    import open_clip
    import torch
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    model,_,preprocess=open_clip.create_model_and_transforms(architecture,pretrained=None)
    state=torch.load(str(checkpoint),map_location="cpu",weights_only=False)
    if isinstance(state,dict) and "state_dict" in state:state=state["state_dict"]
    incompat=model.load_state_dict(state,strict=False)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(f"RemoteCLIP checkpoint incompatible: {incompat}")
    model=model.to(device).eval()
    tok=open_clip.get_tokenizer(architecture)
    return model,preprocess,tok


def clip_stv(device,model_id):
    from transformers import CLIPModel,CLIPProcessor
    model=CLIPModel.from_pretrained(model_id).to(device).eval()
    processor=CLIPProcessor.from_pretrained(model_id)
    return model,processor


def text_vectors(model,tokenizer,source,device):
    import torch
    prompts=[p for pair in PROMPTS[source].values() for p in pair]
    if source=="SAT":
        input_ids=tokenizer(prompts).to(device)
        with torch.inference_mode():
            vec=model.encode_text(input_ids).float()
    else:
        vals=tokenizer(text=prompts,padding=True,truncation=True,return_tensors="pt")
        vals={k:v.to(device) for k,v in vals.items() if k in ("input_ids","attention_mask")}
        with torch.inference_mode():
            vec=model.get_text_features(**vals)
            if not isinstance(vec,torch.Tensor):vec=vec.pooler_output
    return torch.nn.functional.normalize(vec.float(),dim=-1)


def score_image(image,source,model,processor,text_features,device):
    import torch
    if source=="SAT":
        pixel=processor(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            vec=model.encode_image(pixel).float()
    else:
        vals=processor(images=image,return_tensors="pt")
        vals={k:v.to(device) for k,v in vals.items() if k in ("pixel_values",)}
        with torch.inference_mode():
            vec=model.get_image_features(**vals)
            if not isinstance(vec,torch.Tensor):vec=vec.pooler_output
    image_features=torch.nn.functional.normalize(vec.float(),dim=-1)
    cosine=(image_features @ text_features.T)[0].cpu().tolist()
    result={}
    for i,concept in enumerate(PROMPTS[source]):
        positive=float(cosine[2*i]);negative=float(cosine[2*i+1])
        result[concept]={"positive_cosine":positive,"negative_cosine":negative,
                         "margin":positive-negative}
    return result


def detect_objects(image,model,processor,device,box_threshold,text_threshold):
    import torch
    labels=OBJECTS["STV"]
    texts=list(labels.values())
    text=" ".join(texts)
    inputs=processor(images=image,text=text,return_tensors="pt")
    inputs={k:v.to(device) if hasattr(v,"to") else v for k,v in inputs.items()}
    with torch.inference_mode():
        output=model(**inputs)
    result=processor.post_process_grounded_object_detection(
        output,inputs["input_ids"],threshold=box_threshold,
        text_threshold=text_threshold,target_sizes=[image.size[::-1]])[0]
    return {"scores":[float(x) for x in result["scores"].detach().cpu()],
            "labels":[str(x) for x in result.get("text_labels",result.get("labels",[]))],
            "boxes":[[round(float(z),2) for z in x] for x in result["boxes"].detach().cpu()]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True,help="Existing structured v1 20-CBG combined JSONL")
    parser.add_argument("--sat-db",type=Path,required=True)
    parser.add_argument("--stv-db",type=Path,required=True)
    parser.add_argument("--outdir",type=Path,required=True)
    parser.add_argument("--remoteclip-checkpoint",type=Path,required=True)
    parser.add_argument("--remoteclip-architecture",default="ViT-B-32")
    parser.add_argument("--stv-clip-model",default="openai/clip-vit-base-patch32")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--max-image-edge",type=int,default=1024)
    parser.add_argument("--use-grounding-dino",action="store_true")
    parser.add_argument("--dino-model",default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--box-threshold",type=float,default=.30)
    parser.add_argument("--text-threshold",type=float,default=.30)
    args=parser.parse_args()
    if args.max_image_edge<64:parser.error("--max-image-edge too small")
    params={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items()
            if k not in ("outdir",)}
    signature=make_signature(args.baseline,params)
    args.outdir.mkdir(parents=True,exist_ok=True)
    manifest=args.outdir/"run_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())!=signature:
        parser.error("Configuration changed in existing output; choose NEW outdir")
    manifest.write_text(json.dumps(signature,indent=2)+"\n")
    outputs=args.outdir/"visual_ml_scores.jsonl"
    completed=read_progress(outputs)
    groups=read_baseline(args.baseline)
    import torch
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("No ROCm GPU visible; use appropriate GPU allocation or --device cpu")
    sat_model,preprocess,tok=remoteclip(args.device,args.remoteclip_checkpoint,args.remoteclip_architecture)
    sat_text=text_vectors(sat_model,tok,"SAT",args.device)
    stv_model,stv_processor=clip_stv(args.device,args.stv_clip_model)
    stv_text=text_vectors(stv_model,stv_processor,"STV",args.device)
    detector=detector_processor=None
    if args.use_grounding_dino:
        from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
        detector_processor=AutoProcessor.from_pretrained(args.dino_model)
        detector=AutoModelForZeroShotObjectDetection.from_pretrained(args.dino_model).to(args.device).eval()
    total=0;skipped=0;start=time.monotonic()
    with closing(connect_ro(args.sat_db)) as sat,closing(connect_ro(args.stv_db)) as stv:
        with outputs.open("a",encoding="utf-8") as writer:
            for geoid,row in sorted(groups.items()):
                for source,records,db,identifier in (
                    ("SAT",row["sat_records"],sat,"image_id"),
                    ("STV",row["stv_records"],stv,"view_id"),
                ):
                    for ordinal,record in enumerate(records,1):
                        key=(geoid,source,str(record[identifier]))
                        if key in completed:
                            skipped+=1;continue
                        model= sat_model if source=="SAT" else stv_model
                        proc=preprocess if source=="SAT" else stv_processor
                        vectors=sat_text if source=="SAT" else stv_text
                        image=load_image(db,source,record,args.max_image_edge)
                        sims=score_image(image,source,model,proc,vectors,args.device)
                        item={"geoid":geoid,"source":source,
                              "image_id":str(record[identifier]),"image_label":f"{source}_{ordinal}",
                              "concept_scores":sims,
                              "image_size":[image.width,image.height],
                              "model_id":(str(args.remoteclip_checkpoint) if source=="SAT" else args.stv_clip_model)}
                        if args.use_grounding_dino and source=="STV":
                            item["grounding_dino"]=detect_objects(image,detector,detector_processor,
                                args.device,args.box_threshold,args.text_threshold)
                        writer.write(json.dumps(item,ensure_ascii=False)+"\n")
                        writer.flush()
                        total+=1
                        if total%20==0:print(f"New scored images={total}, already_done={skipped}, "
                                              f"elapsed={time.monotonic()-start:.1f}s",flush=True)
    print(f"Done: newly scored images={total}, existing images={skipped}")
    print(f"Score records: {outputs}")


if __name__=="__main__":
    main()
