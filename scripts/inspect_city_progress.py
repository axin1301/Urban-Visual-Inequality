#!/usr/bin/env python3
"""Read progress of all four shards without GPU, model, or DB access.

Supports old JSONL shards (counts only) and new atomic progress_*.json
(per-worker elapsed/ETA). Safe to run while inference writes files.
"""
import argparse
import json
import time
import re
from pathlib import Path


def elapsed(seconds):
    if seconds is None:
        return "n/a"
    seconds = max(0, round(seconds))
    return f"{seconds//3600:02d}:{(seconds//60)%60:02d}:{seconds%60:02d}"


def shard_stats(outdir, rank):
    progress_path = outdir / f"progress_{rank}.json"
    try:
        if progress_path.exists():
            status = json.loads(progress_path.read_text(encoding="utf-8"))
            return {
                "rank": rank, "mode": "timed", "ok": status.get("done"),
                "total": status.get("total"), "pending": status.get("pending"),
                "state": status.get("state"), "elapsed": status.get("elapsed_seconds"),
                "eta": status.get("eta_seconds"), "last_updated": status.get("updated_at_utc"),
                "failures": status.get("failures_this_run", 0)
            }
    except (OSError, ValueError):
        pass
    shard = outdir / f"shard_{rank}.jsonl"
    if not shard.exists():
        return dict(rank=rank, mode="missing", ok=0, total=None, state="not started",
                    pending=None, elapsed=None, eta=None)
    successful = set()
    attempted = set()
    errors = 0
    try:
        with shard.open(encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    # An in-progress append could be incomplete; ignore trailing line.
                    continue
                key = row.get("key")
                if not key:
                    continue
                attempted.add(key)
                if row.get("status") == "ok":
                    successful.add(key)
                if row.get("status") in ("error", "incomplete"):
                    errors += 1
    except (OSError, UnicodeDecodeError) as err:
        return dict(rank=rank, mode="error", state=str(err))
    # The old launcher logs planned shard task counts but no task durations.
    log_path=outdir / f"worker_{rank}.log"
    total=None
    if log_path.is_file():
        try:
            log=log_path.read_text(encoding="utf-8",errors="replace")
            plans=[int(x) for x in re.findall(r"pending=(\d+) tasks",log)]
            if plans:
                total=max(max(plans),len(successful))
        except OSError:
            pass
    return dict(rank=rank, mode="legacy", ok=len(successful), total=total,
                attempted=len(attempted), failures=errors, pending=None,
                state="legacy JSONL", elapsed=None, eta=None)


def show(outdir, baseline=None):
    now=time.monotonic()
    rows = [shard_stats(outdir, rank) for rank in range(4)]
    for r in rows:
        if r["mode"]=="legacy" and r.get("total") is not None and baseline is not None:
            old=baseline.get(r["rank"])
            if old and r.get("ok",0)>old[0]:
                delta=r["ok"]-old[0]
                seconds=now-old[1]
                r["eta"]=((r["total"]-r["ok"])*seconds/delta if delta and seconds>0 else None)
                r["elapsed"]=seconds
    for row in rows:
        numerator = row.get("ok", "?")
        denominator = row.get("total")
        target = f"{numerator}/{denominator if denominator is not None else '?'}"
        print(
            f"shard{row['rank']}: {target:>9}  {row.get('state','?'):16s} "
            f"elapsed={elapsed(row.get('elapsed'))}  "
            f"ETA={elapsed(row.get('eta'))}  "
            f"failures={row.get('failures',0)}"
        )
    if all(row["mode"] == "timed" for row in rows):
        overall_total = sum(r.get("total", 0) for r in rows)
        overall_done = sum(r.get("ok", 0) for r in rows)
        remaining = [r["eta"] for r in rows if r.get("eta") is not None]
        print(f"Overall: {overall_done}/{overall_total}; "
              f"estimated wall-time remaining={elapsed(max(remaining)) if len(remaining)==4 else 'n/a'}")
        print("ETA is approximate, based on each worker's recent run average; excludes unmeasured startup costs.")
    else:
        print("Legacy ETA is estimated only after the watcher observes completed tasks increase.")
        print("For legacy runs, elapsed reflects observation time, NOT full job runtime.")
    return rows,now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--watch", type=int, default=0,
                        help="Refresh every N seconds; default: print once")
    args = parser.parse_args()
    if args.watch < 0:
        parser.error("--watch must be >= 0")
    baseline={}
    while True:
        print(f"\n== {time.strftime('%Y-%m-%d %H:%M:%S')} ==",flush=True)
        rows,now=show(args.outdir,baseline)
        for r in rows:
            if r["mode"]=="legacy":
                rank=r["rank"]
                if rank not in baseline and r.get("ok") is not None:
                    baseline[rank]=(r["ok"],now)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
