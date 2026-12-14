#!/usr/bin/env python3
"""Run the SES audit on four independent two-GCD workers in an existing LUMI allocation."""
import argparse
import collections
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TERMINAL = {"ok", "invalid_output", "planned"}


def read_progress(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def duration(value):
    return "?" if value is None else f"{value / 60:.1f}min"


def show_progress(outdir, workers, start):
    rows = [read_progress(outdir / f"progress_{i}.json") for i, _ in workers]
    known = all("total_tasks" in r and r.get("state") != "sqlite_lookup" for r in rows)
    tasks = sum(r.get("tasks", 0) for r in rows)
    total = sum(r.get("total_tasks", 0) for r in rows)
    selected = sum(r.get("selected_cbgs", 0) for r in rows)
    finished = sum(r.get("finished_cbgs", 0) for r in rows)
    ok = sum(r.get("ok", 0) for r in rows)
    invalid = sum(r.get("invalid_output", 0) for r in rows)
    err = sum(r.get("error", 0) for r in rows)
    pct = min(1.0, tasks / total) if known and total else 0
    bar = "#" * int(pct * 24) + "-" * (24 - int(pct * 24))
    etas = []
    for r, (_, proc) in zip(rows, workers):
        if proc.poll() is not None:
            etas.append(0)
            continue
        n = r.get("tasks", 0) - r.get("prior_done", 0)
        work = r.get("elapsed_seconds", 0) - r.get("sqlite_lookup_seconds", 0) - r.get("model_load_seconds", 0)
        if r.get("state") in {"running", "image_decode", "processor", "generation"} and n > 0 and work > 0:
            etas.append(max(0, r.get("total_tasks", 0) - r.get("tasks", 0)) * work / n)
        else:
            etas.append(None)
    eta = max(etas) if known and all(v is not None for v in etas) else None
    print(f"[{bar}] {pct:.1%} | CBGs {finished}/{selected if known else '?'} | "
          f"Tasks {tasks}/{total if known else '?'} | Valid {ok}, Invalid {invalid}, Errors {err} | "
          f"Elapsed {duration(time.monotonic() - start)} | ETA {duration(eta)}", flush=True)
    for (rank, proc), row in zip(workers, rows):
        phase = row.get("state", "starting")
        if proc.poll() is not None:
            phase = f"{phase} (exit={proc.returncode})"
        context = "/".join(str(row.get(k, "")) for k in ("batch_task", "batch_modality", "batch_context")).strip("/")
        print(f"  W{rank} | {phase} | CBG {row.get('finished_cbgs', 0)}/{row.get('selected_cbgs', '?')} | "
              f"tasks {row.get('tasks', 0)}/{row.get('total_tasks', '?')} | "
              f"{','.join(row.get('current_cbgs', []))} {context}", flush=True)


def diagnostics(outdir):
    """Report retained outcomes, timing by worker and batch, and invalid-output examples."""
    records = {}
    for path in sorted(outdir.glob("shard_*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                old = records.get(row["key"])
                if old is None or old.get("status") not in TERMINAL or row.get("status") in TERMINAL:
                    records[row["key"]] = row
    rows = list(records.values())
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["task"], row["condition"], row["geo_condition"])].append(row)
    path = outdir / "diagnostics.txt"
    with path.open("w", encoding="utf-8") as f:
        print("=== Worker progress and stage timings (seconds) ===", file=f)
        for i in range(4):
            print(json.dumps(read_progress(outdir / f"progress_{i}.json")), file=f)
        print("\n=== Performance by task ===", file=f)
        print("task condition geo_condition tasks avg_amortized_seconds avg_tokens invalid errors", file=f)
        for key, items in sorted(groups.items()):
            n = len(items)
            print(*key, n, round(sum(x.get("elapsed_seconds", 0) for x in items) / n, 2),
                  round(sum(x.get("qc", {}).get("generated_tokens", 0) for x in items) / n, 2),
                  sum(x.get("status") == "invalid_output" for x in items),
                  sum(x.get("status") == "error" for x in items), file=f)
        print("\n=== Batch timings (unique batches; no double counting) ===", file=f)
        batches = {x["batch_id"]: x for x in rows if "batch_id" in x}
        print("batches:", len(batches), "generated requests:", sum(x.get("batch_generated_requests", 0) for x in batches.values()), file=f)
        for name in ("batch_image_decode_seconds", "batch_processor_seconds", "batch_generation_seconds", "batch_wall_seconds"):
            print(name, round(sum(x.get(name, 0) for x in batches.values()), 2), file=f)
        invalid = [x for x in rows if x.get("status") == "invalid_output"]
        print("\n=== Invalid reasons ===", file=f)
        print(collections.Counter(e for x in invalid for e in x.get("qc", {}).get("parse_errors", [])), file=f)
        for row in invalid[:3]:
            print(row["task"], row["condition"], row["geo_condition"], row.get("qc"), file=f)
            print(row.get("text", ""), "\n---", file=f)
        print("\n=== Infrastructure errors (first 5) ===", file=f)
        for row in [x for x in rows if x.get("status") == "error"][:5]:
            print(row["geoid"], row["task"], row["condition"], row.get("error"), file=f)
    print(f"Diagnostics: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--progress-interval", type=float, default=10)
    args, forward = parser.parse_known_args()
    if args.progress_interval < 1:
        parser.error("--progress-interval must be at least one second")
    owned = {"--out", "--num-shards", "--shard-id", "--progress-file"}
    if any(v.split("=", 1)[0] in owned for v in forward):
        parser.error("Launcher owns output, shard and progress arguments")
    dry = "--dry-run" in forward
    if not dry:
        import torch
        if torch.cuda.device_count() != 8:
            parser.error("Need 8 visible ROCm GPU devices in an existing allocation")
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / ".launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        workers = []
        start = time.monotonic()
        try:
            for rank in range(4):
                env = os.environ.copy()
                for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
                    env.pop(var, None)
                env["ROCR_VISIBLE_DEVICES"] = f"{2*rank},{2*rank+1}"
                env["OMP_NUM_THREADS"] = "7"
                env["TOKENIZERS_PARALLELISM"] = "false"
                status = outdir / f"progress_{rank}.json"
                status.write_text(json.dumps({"state": "starting"}) + "\n")
                cmd = [sys.executable, "-u", str(ROOT / "scripts" / "generate_ses_sqlite.py"), *forward,
                       "--num-shards", "4", "--shard-id", str(rank),
                       "--out", str(outdir / f"shard_{rank}.jsonl"),
                       "--progress-file", str(status)]
                with (outdir / f"worker_{rank}.log").open("a", encoding="utf-8") as log:
                    log.write(f"\n--- Worker {rank} GPUs {env['ROCR_VISIBLE_DEVICES']} ---\n")
                    log.flush()
                    proc = subprocess.Popen(cmd, cwd=Path.cwd(), env=env, stdout=log, stderr=subprocess.STDOUT)
                workers.append((rank, proc))
            while any(p.poll() is None for _, p in workers):
                show_progress(outdir, workers, start)
                time.sleep(args.progress_interval)
            show_progress(outdir, workers, start)
        except BaseException:
            for _, p in workers:
                if p.poll() is None:
                    p.terminate()
            for _, p in workers:
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            raise
        diagnostics(outdir)
        if any(p.returncode for _, p in workers):
            raise SystemExit("Some workers failed; inspect worker logs and diagnostics.txt.")


if __name__ == "__main__":
    main()
