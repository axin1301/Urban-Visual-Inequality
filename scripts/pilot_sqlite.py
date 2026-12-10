#!/usr/bin/env python3
"""One-city, SQLite-backed SAT/STV/FUSION pilot. BLOBs fetched only when needed."""
import argparse
import csv
import hashlib
import json
import random
import re
import sqlite3
import time
import os
from datetime import datetime, timezone
import traceback
from contextlib import closing
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "prompts"


def connect_ro(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def shard_for_geoid(geoid, shard_count):
    """Stable CBG sharding independent of Python hash randomization."""
    return int(hashlib.sha256(geoid.encode("ascii")).hexdigest(), 16) % shard_count


def sample_ids(ids, maximum, seed, key):
    ids = sorted(set(ids), key=str)
    rng = random.Random(int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:16], 16))
    return sorted(rng.sample(ids, min(len(ids), maximum)), key=str)


def read_cbg_list(path, city):
    """Read an explicit sampled CBG list, validating identifiers and city."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "geoid" not in reader.fieldnames:
            raise ValueError(f"{path}: expected CSV column geoid")
        selected = set()
        for row in reader:
            if "city" in reader.fieldnames and row["city"].strip() != city:
                raise ValueError(f"{path}: city mismatch for GEOID {row['geoid']}")
            geoid = row["geoid"].strip()
            if len(geoid) != 12 or not geoid.isdigit():
                raise ValueError(f"{path}: invalid GEOID {geoid!r}")
            if geoid in selected:
                raise ValueError(f"{path}: duplicate GEOID {geoid}")
            selected.add(geoid)
    if not selected:
        raise ValueError(f"{path}: no CBGs selected")
    return selected

def all_cbgs(sat_db, stv_db, city, lookup=None):
    """City geographic lookup defines full universe when provided; otherwise union of DB CBGs."""
    pool = set()
    if lookup:
        import pandas as pd
        df = pd.read_csv(lookup, dtype=str, encoding="utf-8-sig")
        hit = df.loc[df["City Name"].str.strip().eq(city), "CBG Code"].dropna()
        pool.update(hit.str.strip().tolist())
    else:
        for db in (sat_db, stv_db):
            pool.update(str(r[0]) for r in db.execute(
                "SELECT DISTINCT cbg_code FROM cbg WHERE city_name=?", (city,)
            ))
    for geoid in sorted(pool):
        if len(geoid) != 12 or not geoid.isdigit():
            raise ValueError(f"Expected 12-digit block-group CBG Code; got {geoid!r}")
        yield geoid


def sat_candidates(db, city, geoid, year=None):
    q = """SELECT c.image_id, c.year, c.source_year
           FROM cbg c WHERE c.city_name=? AND c.cbg_code=?
             AND c.status='ready'
             AND EXISTS(SELECT 1 FROM images i WHERE i.image_id=c.image_id)"""
    params = [city, geoid]
    if year is not None:
        q += " AND c.year=?"
        params.append(year)
    return [dict(image_id=x, year=y, source_year=z) for x,y,z in db.execute(q,params)]


def stv_candidates(db, city, geoid, year=None):
    q = """SELECT DISTINCT v.view_id, v.image_id, v.latitude, v.longitude,
                  c.year, c.source_year
           FROM cbg c
           JOIN view_cbg m ON m.cbg_id=c.cbg_id
           JOIN views v ON v.view_id=m.view_id
           WHERE c.city_name=? AND c.cbg_code=?
             AND EXISTS(SELECT 1 FROM images i WHERE i.view_id=v.view_id)"""
    params = [city, geoid]
    if year is not None:
        q += " AND c.year=?"
        params.append(year)
    q += " ORDER BY v.view_id"
    return [dict(view_id=x, panorama_id=y, latitude=lat, longitude=lon,
                 year=yr, source_year=src) for x,y,lat,lon,yr,src in db.execute(q,params)]


def load_image(db, modality, record, edge):
    from PIL import Image, ImageOps
    if modality == "SAT":
        row=db.execute("SELECT png FROM images WHERE image_id=?", (record["image_id"],)).fetchone()
    else:
        row=db.execute("SELECT image FROM images WHERE view_id=?", (record["view_id"],)).fetchone()
    if row is None:
        raise FileNotFoundError(f"{modality} record missing: {record}")
    with Image.open(BytesIO(row[0])) as opened:
        image=ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((edge,edge))
        return image.copy()


def model_setup(config):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU detected. On ROCm, PyTorch still uses torch.cuda APIs.")
    expected = int(config.get("expected_visible_gpus", 0))
    if expected and torch.cuda.device_count() != expected:
        raise RuntimeError(f"Expected {expected} GPUs per worker, got {torch.cuda.device_count()}. Check ROCR_VISIBLE_DEVICES and Slurm binding.")
    print(f"Worker sees {torch.cuda.device_count()} GPUs: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}", flush=True)
    processor=AutoProcessor.from_pretrained(config["model_id"],trust_remote_code=False)
    model=AutoModelForImageTextToText.from_pretrained(
        config["model_id"],torch_dtype=getattr(torch,config["dtype"]),
        device_map=config["device_map"],trust_remote_code=False)
    return model.eval(),processor



STRUCTURED_CONCEPTS = (
    "tree_canopy", "green_space", "parks_recreation", "sports_fields",
    "playgrounds", "community_gardens", "visible_litter", "graffiti",
    "visible_building_damage", "facade_wear", "vacant_or_open_lot",
    "parking_presence",
)
STRUCTURED_STATUSES = {"present", "absent", "uncertain", "not_assessable"}
STRUCTURED_CERTAINTIES = {"high", "medium", "low"}
STRUCTURED_SCOPES = {"all", "most", "some", "localized", "unknown"}


def parse_structured_output(text, condition, num_sat, num_stv):
    """Validate all 12 concepts, image references, and a narrative, without filling gaps."""
    expected_ids = (
        {f"SAT_{i+1}" for i in range(num_sat)} |
        {f"STV_{i+1}" for i in range(num_stv)}
    )
    stripped = (text or "").strip()
    if stripped.startswith(chr(96) * 3):
        stripped = stripped.strip(chr(96)).strip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    errors = []
    try:
        doc = json.loads(stripped)
    except (ValueError, TypeError) as exc:
        return None, {"complete": False, "parse_errors": [f"invalid_json: {exc}"]}
    if not isinstance(doc, dict):
        return None, {"complete": False, "parse_errors": ["root_must_be_object"]}
    if set(doc) != {"modality", "assessments", "narrative"}:
        errors.append("top_level_keys_incorrect")
    if doc.get("modality") != condition:
        errors.append("modality_mismatch")
    assessments = doc.get("assessments")
    if not isinstance(assessments, list) or len(assessments) != len(STRUCTURED_CONCEPTS):
        errors.append("assessment_count_not_12")
        assessments = assessments if isinstance(assessments, list) else []
    observed = []
    for item in assessments:
        if not isinstance(item, dict):
            errors.append("assessment_not_object")
            continue
        if set(item) != {"concept", "status", "certainty", "scope", "image_ids", "evidence"}:
            errors.append("assessment_keys_incorrect")
        observed.append(item.get("concept"))
        if item.get("status") not in STRUCTURED_STATUSES:
            errors.append("invalid_status")
        if item.get("certainty") not in STRUCTURED_CERTAINTIES:
            errors.append("invalid_certainty")
        if item.get("scope") not in STRUCTURED_SCOPES:
            errors.append("invalid_scope")
        image_ids = item.get("image_ids")
        if not isinstance(image_ids, list) or any(
            not isinstance(image_id, str) or image_id not in expected_ids
            for image_id in (image_ids if isinstance(image_ids, list) else [])
        ):
            errors.append("invalid_image_ids")
        if item.get("status") == "present" and not image_ids:
            errors.append("present_without_image_evidence")
        if not isinstance(item.get("evidence"), str) or not item["evidence"].strip():
            errors.append("missing_evidence")
    if observed != list(STRUCTURED_CONCEPTS):
        errors.append("concept_order_or_identity_mismatch")
    narrative = doc.get("narrative")
    if not isinstance(narrative, str) or len(narrative.split()) < 25:
        errors.append("narrative_missing_or_too_short")
    return doc, {
        "complete": not errors,
        "parse_errors": sorted(set(errors)),
        "concepts_found": len(observed),
        "narrative_words": len(narrative.split()) if isinstance(narrative, str) else 0,
    }


STANDARDIZED_HEADINGS = (
    "Vegetation", "Built form", "Building condition", "Outdoor amenities",
    "Visible deterioration", "Variation across images",
)


def standardized_quality(text):
    """Check all six fixed headings in order and with nonempty responses."""
    headings = re.findall(r"(?m)^\s*([1-6])[.)]\s*([^:\n]+):\s*([^\n]*)", text)
    expected = [(str(i), label) for i, label in enumerate(STANDARDIZED_HEADINGS, 1)]
    observed = [(number, label.strip()) for number, label, _ in headings]
    return {
        "complete": observed == expected and all(value.strip() for _, _, value in headings),
        "dimensions_found": len(headings),
        "headings_in_order": observed == expected,
    }



def infer(model, processor, condition, style, sats, stvs, config):
    import torch
    # Keep each image physically present in the same batch and mark its modality.
    content=[]
    if sats:
        if condition=="FUSION": content.append({"type":"text","text":"SET A: SATELLITE"})
        for index,im in enumerate(sats,1):
            if style.startswith("structured"): content.append({"type":"text","text":f"Attached satellite image SAT_{index}:"})
            content.append({"type":"image","image":im})
    if stvs:
        if condition=="FUSION": content.append({"type":"text","text":"SET B: STREET VIEW"})
        for index,im in enumerate(stvs,1):
            if style.startswith("structured"): content.append({"type":"text","text":f"Attached street-view image STV_{index}:"})
            content.append({"type":"image","image":im})
    content.append({"type":"text","text":(PROMPTS/f"{style}_{condition.lower()}.txt").read_text()})
    messages=[{"role":"system","content":[{"type":"text","text":(PROMPTS/"system.txt").read_text()}]},
              {"role":"user","content":content}]
    try:
        inputs=processor.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt")
    except Exception as exc:
        raise RuntimeError(f"prompt_processing: {type(exc).__name__}: {exc}") from exc
    # In auto device-map mode, input tensors start on the first parameter's device.
    inputs=inputs.to(next(model.parameters()).device)
    try:
        with torch.inference_mode():
            outputs=model.generate(**inputs, do_sample=False,
                max_new_tokens=config["max_new_tokens"],
                return_dict_in_generate=True)
    except Exception as exc:
        raise RuntimeError(f"generation: {type(exc).__name__}: {exc}") from exc
    token_ids=outputs.sequences[0][inputs["input_ids"].shape[1]:]
    tokens_generated=int(token_ids.shape[0])
    eos_ids=model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids=processor.tokenizer.eos_token_id
    if eos_ids is None:
        eos_ids=[]
    elif isinstance(eos_ids,int):
        eos_ids=[eos_ids]
    last_token=int(token_ids[-1]) if tokens_generated else None
    stopped_at_eos=last_token in eos_ids
    hit_token_limit=tokens_generated >= int(config["max_new_tokens"]) and not stopped_at_eos
    text=processor.decode(token_ids,skip_special_tokens=True).strip()
    qc={"generated_tokens":tokens_generated,"stopped_at_eos":stopped_at_eos,
        "hit_token_limit":hit_token_limit,
        "word_count":len(text.split())}
    if style=="standardized":
        qc.update(standardized_quality(text))
    elif style.startswith("structured"):
        parsed,structured_qc=parse_structured_output(text,condition,len(sats),len(stvs))
        qc.update(structured_qc)
        if parsed is not None:
            qc["parsed_structured"]=parsed
    else:
        qc["complete"]=bool(text)
    return text,qc


def timestamp_utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def fmt_time(seconds):
    if seconds is None: return 'unknown'
    sec=max(0,round(seconds))
    return f'{sec//3600:02d}:{(sec//60)%60:02d}:{sec%60:02d}'

def write_progress(path, payload):
    if path is None: return
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w',encoding='utf-8') as fh:
        json.dump({'updated_at_utc': timestamp_utc(), **payload},fh)
        fh.write('\n')
    os.replace(temp,path)

def load_completed(path, dry_run):
    """Recover successful tasks; discard only a torn final JSONL line."""
    done=set()
    if not path.exists(): return done
    with path.open("r+b") as fh:
        fh.seek(0,2)
        size=fh.tell()
        fh.seek(0)
        while True:
            offset=fh.tell()
            line=fh.readline()
            if not line: break
            if not line.strip(): continue
            try:
                obj=json.loads(line)
            except (ValueError,UnicodeDecodeError) as err:
                if fh.tell()==size and not line.endswith(b"\n"):
                    fh.truncate(offset)
                    print(f"Recovered interrupted final JSONL line at offset={offset}",flush=True)
                    break
                raise RuntimeError(f"Corrupt checkpoint at byte {offset} in {path}") from err
            if obj.get("status")=="ok" or (dry_run and obj.get("status")=="planned"):
                done.add(obj["key"])
    return done

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--city",required=True,help="Exact city_name, e.g. 'Boston city'")
    p.add_argument("--sat-db",type=Path,required=True)
    p.add_argument("--stv-db",type=Path,required=True)
    p.add_argument("--lookup",type=Path,help="Full Geographic_Lookup_Table_Between_City_CBG.csv")
    p.add_argument("--config",type=Path,default=ROOT/"configs/pilot.json")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--year",type=int,default=None,help="Optional filter on cbg.year in BOTH DBs")
    p.add_argument("--max-cbgs",type=int,default=0,help="0 = all eligible BGs; first N eligible for smoke test")
    p.add_argument("--cbg-list",type=Path,help="CSV with geoid and optional city; only these CBGs are processed")
    p.add_argument("--paired-only",action="store_true",help="Only CBGs with both SAT and STV")
    p.add_argument("--num-shards",type=int,default=1,help="Number of independent CBG workers")
    p.add_argument("--shard-id",type=int,default=0,help="Worker index, from 0 to num-shards-1")
    p.add_argument("--dry-run",action="store_true",help="Do not fetch BLOBs or load a model")
    p.add_argument("--progress-file",type=Path,help="Atomic JSON progress including ETA")
    p.add_argument("--log-every",type=int,default=10)
    args=p.parse_args()
    if args.log_every<1: p.error("--log-every must be >=1")
    run_start=time.monotonic()
    cfg=json.loads(args.config.read_text())
    if args.num_shards<1 or not 0<=args.shard_id<args.num_shards:
        p.error("Require num-shards >= 1 and 0 <= shard-id < num-shards")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    # One writer per shard; never resume while the original worker is active.
    completed=load_completed(args.out,args.dry_run)
    with closing(connect_ro(args.sat_db)) as sat_db, closing(connect_ro(args.stv_db)) as stv_db:
        cbgs=list(all_cbgs(sat_db,stv_db,args.city,args.lookup))
        if args.cbg_list:
            selected=read_cbg_list(args.cbg_list,args.city)
            unknown=selected.difference(cbgs)
            if unknown:
                raise ValueError(f"CBG list includes {len(unknown)} GEOIDs outside the city lookup; examples={sorted(unknown)[:5]}")
            cbgs=[geoid for geoid in cbgs if geoid in selected]
            print(f"Explicit CBG sample: {len(cbgs)} CBGs from {args.cbg_list}",flush=True)
        # Metadata only: candidate IDs are cheap, and images remain in SQLite.
        tasks=[]
        eligible=0
        total_assigned=0
        for geoid in cbgs:
            if args.cbg_list and args.max_cbgs==0 and shard_for_geoid(geoid,args.num_shards)!=args.shard_id:
                continue
            sat=sat_candidates(sat_db,args.city,geoid,args.year)
            stv=stv_candidates(stv_db,args.city,geoid,args.year)
            if args.paired_only and (not sat or not stv):
                continue
            eligible+=1
            if args.max_cbgs and eligible>args.max_cbgs:
                break
            if shard_for_geoid(geoid,args.num_shards)!=args.shard_id:
                continue
            sat_map={str(item["image_id"]):item for item in sat}
            stv_map={str(item["view_id"]):item for item in stv}
            sat_selected=[sat_map[v] for v in sample_ids(sat_map,cfg["max_sat_images"],cfg["seed"],geoid+":SAT")]
            stv_selected=[stv_map[v] for v in sample_ids(stv_map,cfg["max_stv_images"],cfg["seed"],geoid+":STV")]
            for condition in cfg["conditions"]:
                a=sat_selected if condition in ("SAT","FUSION") else []
                b=stv_selected if condition in ("STV","FUSION") else []
                if (condition=="SAT" and not a) or (condition=="STV" and not b) or (condition=="FUSION" and (not a or not b)):
                    continue
                for style in cfg["prompts"]:
                    key=f"{args.city}|{geoid}|{args.year}|{condition}|{style}"
                    total_assigned+=1
                    if key not in completed:
                        tasks.append(dict(key=key,city=args.city,geoid=geoid,
                                          year_filter=args.year,condition=condition,
                                          prompt_type=style,sat_records=a,stv_records=b))
        prior_done=total_assigned-len(tasks)
        planning_s=time.monotonic()-run_start
        print(f"Shard={args.shard_id}/{args.num_shards}; City={args.city!r}; "
              f"assigned={total_assigned} already_ok={prior_done} pending={len(tasks)} "
              f"planning={fmt_time(planning_s)}",flush=True)
        progress=dict(shard_id=args.shard_id,num_shards=args.num_shards,
                      state="planned" if args.dry_run else "loading_model",
                      total=total_assigned,done=prior_done,prior_done=prior_done,
                      run_done=0,pending=len(tasks),failures_this_run=0,
                      elapsed_seconds=round(planning_s,2),
                      avg_seconds_per_task=None,eta_seconds=None)
        write_progress(args.progress_file,progress)
        if not tasks:
            progress.update(state="dry_run_complete" if args.dry_run else "complete",eta_seconds=0)
            write_progress(args.progress_file,progress)
            print("All tasks already completed; nothing to rerun.",flush=True)
            return
        model=processor=None
        if not args.dry_run:
            model,processor=model_setup(cfg)
            progress.update(state="running",
                            model_load_seconds=round(time.monotonic()-run_start-planning_s,2))
            write_progress(args.progress_file,progress)
        inference_start=time.monotonic()
        # Cache images only within a single CBG; never materialize the full city.
        previous=None
        failures=0
        successful_run=0
        cached_sat=cached_stv=None
        with args.out.open("a",encoding="utf-8") as f:
            for i,t in enumerate(tasks,1):
                task_start=time.monotonic()
                if t["geoid"]!=previous:
                    previous=t["geoid"]
                    cached_sat=cached_stv=None
                result={**t,"model_id":cfg["model_id"],"status":"planned" if args.dry_run else "error"}
                if not args.dry_run:
                    phase="image_loading"
                    try:
                        if t["sat_records"] and cached_sat is None:
                            cached_sat=[load_image(sat_db,"SAT",x,cfg["max_image_edge"]) for x in t["sat_records"]]
                        if t["stv_records"] and cached_stv is None:
                            cached_stv=[load_image(stv_db,"STV",x,cfg["max_image_edge"]) for x in t["stv_records"]]
                        phase="inference"
                        result["text"],result["quality"]=infer(
                            model,processor,t["condition"],t["prompt_type"],
                            cached_sat if t["sat_records"] else [],
                            cached_stv if t["stv_records"] else [],cfg)
                        if t["prompt_type"].startswith("structured"):
                            result["structured"]=result["quality"].pop("parsed_structured",None)
                        if result["quality"]["hit_token_limit"] or not result["quality"]["complete"]:
                            result["status"]="incomplete"
                            failures+=1
                            print(f"INCOMPLETE {t['key']}: {result['quality']}",flush=True)
                        else:
                            result["status"]="ok"
                    except Exception as exc:
                        failures+=1
                        result["error"]=f"{type(exc).__name__}: {exc}"
                        result["phase"]=phase
                        result["traceback"]=traceback.format_exc(limit=12)
                        if failures==1:
                            print("FIRST TASK ERROR:", result["traceback"], flush=True)
                if result["status"]=="ok":
                    successful_run+=1
                result["elapsed_seconds"]=round(time.monotonic()-task_start,3)
                result["finished_at_utc"]=timestamp_utc()
                f.write(json.dumps(result,ensure_ascii=False,default=str)+"\n")
                f.flush()
                avg=(time.monotonic()-inference_start)/i
                left=len(tasks)-i
                remaining_success=total_assigned-prior_done-successful_run
                progress.update(
                    state=("dry_run" if left else "dry_run_complete") if args.dry_run
                          else ("running" if left else ("needs_retry" if failures else "complete")),
                    done=prior_done+i if args.dry_run else prior_done+successful_run,
                    attempted=prior_done+i,
                    run_done=i,successful_this_run=successful_run,
                    pending=left if args.dry_run else remaining_success,
                    failures_this_run=failures,
                    last_task_seconds=result["elapsed_seconds"],
                    last_status=result["status"],
                    elapsed_seconds=round(time.monotonic()-run_start,2),
                    avg_seconds_per_task=round(avg,2),
                    eta_seconds=round(left*avg,1) if left else (0 if not failures else None))
                write_progress(args.progress_file,progress)
                if i%args.log_every==0 or i==len(tasks):
                    print(f"Shard={args.shard_id}: {prior_done+successful_run}/{total_assigned} ok "
                          f"(new {i}/{len(tasks)}, errors={failures}); "
                          f"last={result['status']} {result['elapsed_seconds']:.1f}s; "
                          f"elapsed={fmt_time(progress['elapsed_seconds'])}; "
                          f"avg={avg:.1f}s/task ETA={fmt_time(progress['eta_seconds'])}",
                          flush=True)
        if failures:
            raise RuntimeError(f"{failures}/{len(tasks)} tasks failed; inspect the shard JSONL and retry. Successful tasks are retained.")


if __name__=="__main__":
    main()
