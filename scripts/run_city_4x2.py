#!/usr/bin/env python3
"""Launch 4 independent Qwen3-VL workers, each using 2 ROCm GCDs, without sbatch.

Run inside an EXISTING allocation exposing 8 GPUs, not on a login node.
Each worker owns a stable CBG shard and writes a separate JSONL/log.
"""
import argparse
import os
import subprocess
import sys
import time
import json
import hashlib
import fcntl
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_signature(args):
    """Prevent accidentally resuming different models/prompts/samples into one output."""
    prompt_dir=ROOT / "prompts"
    files=[args.config, *sorted(prompt_dir.glob("*.txt"))]
    hashes={str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    if args.cbg_list:
        hashes["cbg_sample_sha256"]=hashlib.sha256(args.cbg_list.read_bytes()).hexdigest()
    return dict(city=args.city,max_cbgs=args.max_cbgs,
                sample=str(args.cbg_list.resolve()) if args.cbg_list else None,
                sat_db=str(args.sat_db.resolve()),stv_db=str(args.stv_db.resolve()),
                lookup=str(args.lookup.resolve()),hashes=hashes)

def worker_command(args, rank):
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts/pilot_sqlite.py"),
        "--city", args.city,
        "--sat-db", str(args.sat_db),
        "--stv-db", str(args.stv_db),
        "--lookup", str(args.lookup),
        "--paired-only",
        "--num-shards", "4", "--shard-id", str(rank),
        "--config", str(args.config),
        "--out", str(args.outdir / f"shard_{rank}.jsonl"),
    ]
    if args.max_cbgs:
        cmd.extend(["--max-cbgs", str(args.max_cbgs)])
    if args.cbg_list:
        cmd.extend(["--cbg-list", str(args.cbg_list.resolve())])
    cmd.extend(["--progress-file", str((args.outdir / f"progress_{rank}.json").resolve()),
                "--log-every", str(args.log_every)])
    if args.dry_run:
        cmd.append("--dry-run")
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default_root = Path(os.environ.get(
        "UVI_ROOT", "/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality"
    ))
    p.add_argument("--city", default="Boston city")
    p.add_argument("--sat-db", type=Path, default=default_root / "CBG_satellite_z15_black.sqlite")
    p.add_argument("--stv-db", type=Path, default=default_root / "stv_images.sqlite")
    p.add_argument("--lookup", type=Path, default=default_root /
                   "CBD-city-data/Basic_Geographic_Statistics/Geographic_Lookup_Table_Between_City_CBG.csv")
    p.add_argument("--config", type=Path, default=ROOT / "configs/pilot_2gpu.json")
    p.add_argument("--max-cbgs", type=int, default=20,
                   help="Total first N paired CBGs across ALL workers; 0 means entire city")
    p.add_argument("--outdir", type=Path, default=Path("results/boston_20cbgs_v3_8gpu"))
    p.add_argument("--cbg-list", type=Path, help="SES-stratified sample CSV; process exactly these GEOIDs")
    p.add_argument("--dry-run", action="store_true", help="Plan tasks without GPUs/model/images")
    p.add_argument("--progress-interval",type=int,default=60,help="Seconds between four-worker summaries")
    p.add_argument("--log-every",type=int,default=10,help="Worker log frequency in tasks")
    args = p.parse_args()
    if args.progress_interval<5 or args.log_every<1:
        p.error("--progress-interval must be >=5 and --log-every >=1")
    if args.max_cbgs < 0:
        p.error("--max-cbgs must be >= 0")
    if args.cbg_list and args.max_cbgs not in (0, 20):
        p.error("When using --cbg-list, omit --max-cbgs or set --max-cbgs 0")
    if args.cbg_list:
        args.max_cbgs=0
    for path in (args.sat_db, args.stv_db, args.lookup, args.config, *([args.cbg_list] if args.cbg_list else [])):
        if not path.is_file():
            p.error(f"Required file not found: {path}")
    if not args.dry_run:
        try:
            import torch
        except ImportError as exc:
            p.error(f"ROCm PyTorch is required: {exc}")
        visible = torch.cuda.device_count()
        if visible != 8:
            p.error(f"Need exactly 8 visible ROCm GPU devices, got {visible}. "
                    "Run on a full-node GPU allocation; not a login node.")
    args.outdir=args.outdir.resolve()
    args.outdir.mkdir(parents=True, exist_ok=True)
    # Keep the lock handle open until launcher exits, including while workers run.
    lock_handle=(args.outdir / ".runner.lock").open("a+")
    try:
        fcntl.flock(lock_handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error(f"Another new-version launcher already owns {args.outdir}; do not run the same shards concurrently")
    signature=run_signature(args)
    manifest=args.outdir / "run_manifest.json"
    if manifest.exists():
        original=json.loads(manifest.read_text(encoding="utf-8"))
        if original != signature:
            p.error(f"Run settings changed for {args.outdir}; use a NEW output directory to avoid mixing outputs")
    else:
        if any((args.outdir / f"shard_{rank}.jsonl").exists() and
               (args.outdir / f"shard_{rank}.jsonl").stat().st_size>0 for rank in range(4)):
            print("WARNING: resuming legacy shard files without an earlier manifest; "
                  "confirm model, prompts, CBG sample and config are unchanged.",flush=True)
        manifest.write_text(json.dumps(signature,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    workers = []
    try:
        for rank in range(4):
            env = os.environ.copy()
            # Each worker gets exactly two GCDs. These variables must be set
            # BEFORE importing torch, so every worker has its own process.
            for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                             "GPU_DEVICE_ORDINAL"):
                env.pop(variable, None)
            env["ROCR_VISIBLE_DEVICES"] = f"{2*rank},{2*rank+1}"
            env["OMP_NUM_THREADS"] = "7"
            env["TOKENIZERS_PARALLELISM"] = "false"
            command = worker_command(args, rank)
            # Empty shards must still have files so merging works.
            (args.outdir / f"shard_{rank}.jsonl").touch(exist_ok=True)
            logfile = args.outdir / f"worker_{rank}.log"
            # Append logs on resume; JSONL is append-only and successful tasks are skipped.
            handle = logfile.open("a", encoding="utf-8")
            handle.write(f"\n--- Worker {rank} launched; GPU mask {env['ROCR_VISIBLE_DEVICES']} ---\n")
            handle.flush()
            try:
                proc = subprocess.Popen(command, cwd=ROOT, env=env,
                                        stdout=handle, stderr=subprocess.STDOUT)
            finally:
                handle.close()
            workers.append((rank, proc, logfile))
            print(f"Worker {rank}: GPUs {env['ROCR_VISIBLE_DEVICES']}; "
                  f"pid={proc.pid}; log={logfile}", flush=True)
        print("Monitoring worker progress; worker status files are updated after every task.",flush=True)
        while any(proc.poll() is None for _,proc,_ in workers):
            time.sleep(args.progress_interval)
            summaries=[]
            for rank,proc,_ in workers:
                statusfile=args.outdir / f"progress_{rank}.json"
                try:
                    status=json.loads(statusfile.read_text(encoding="utf-8"))
                    state=status.get("state","unknown")
                    summaries.append((rank,state,status.get("done"),status.get("total"),
                                      status.get("eta_seconds")))
                except (OSError,ValueError):
                    summaries.append((rank,"initializing",None,None,None))
            for rank,state,done,total,eta in summaries:
                eta_text=("?" if eta is None else f"{eta/60:.1f}min")
                print(f"  shard{rank}: {done if done is not None else '?'}"
                      f"/{total if total is not None else '?'} "
                      f"{state} ETA={eta_text}",flush=True)
            print("  Overall completion determined by slowest active shard; ETAs are estimates.",flush=True)
        failures=[]
        for rank,proc,logfile in workers:
            code=proc.wait()
            print(f"Worker {rank}: exit={code}",flush=True)
            if code:
                failures.append((rank,code,logfile))
        if failures:
            for rank, code, logfile in failures:
                print(f"FAILED worker {rank} exit={code}; inspect {logfile}", file=sys.stderr)
            raise SystemExit(1)
        # Import only now so launching workers does not require the merge script
        # as a package; all shard files exist (even when no tasks for a shard).
        combined = args.outdir / "combined.jsonl"
        merge_cmd = [sys.executable, str(ROOT / "scripts/merge_pilot_shards.py"),
                     "--inputs", *[str(args.outdir / f"shard_{i}.jsonl") for i in range(4)],
                     "--out", str(combined)]
        subprocess.run(merge_cmd, check=True, cwd=ROOT)
        print(f"Combined output: {combined}", flush=True)
    except KeyboardInterrupt:
        print("Interrupted: terminating workers; existing JSONL results are preserved.", file=sys.stderr)
        for _, proc, _ in workers:
            if proc.poll() is None:
                proc.terminate()
        for _, proc, _ in workers:
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill()
        raise SystemExit(130)


if __name__ == "__main__":
    main()
