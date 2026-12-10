#!/bin/bash
# Run inside an existing full LUMI-G allocation with 8 visible GCDs.
# First argument is output directory; remaining arguments are passed to generator.
set -euo pipefail
if (( $# < 1 )); then
  echo "Usage: bash scripts/run_ses_4x2.sh OUTDIR [generator arguments...]" >&2
  exit 2
fi
OUTDIR="$1"
shift
for arg in "$@"; do
  case "$arg" in
    --out|--out=*|--num-shards|--num-shards=*|--shard-id|--shard-id=*|--progress-file|--progress-file=*)
      echo "Launcher owns output, shard and progress arguments." >&2; exit 2 ;;
  esac
done
cd "$(dirname "$0")/.."
mkdir -p "$OUTDIR"
# Prevent two launchers from opening the same set of shards.
exec 9>"$OUTDIR/.launcher.lock"
flock -n 9 || { echo "Output directory already has an active launcher" >&2; exit 1; }
dry_run=0
for arg in "$@"; do [[ "$arg" == "--dry-run" ]] && dry_run=1; done
if (( ! dry_run )); then
  python -c 'import torch; assert torch.cuda.device_count() == 8, "Need eight visible ROCm GPU devices"'
fi
# Match the repository's existing run_city_4x2.py GPU isolation.
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait || true
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
for rank in 0 1 2 3; do
  (
    export ROCR_VISIBLE_DEVICES="$((2*rank)),$((2*rank+1))"
    export OMP_NUM_THREADS=7 TOKENIZERS_PARALLELISM=false
    exec python -u scripts/generate_ses_sqlite.py "$@" \
      --num-shards 4 --shard-id "$rank" \
      --out "$OUTDIR/shard_$rank.jsonl" \
      --progress-file "$OUTDIR/progress_$rank.json"
  ) >> "$OUTDIR/worker_$rank.log" 2>&1 &
  pids+=("$!")
done
failed=0
for rank in 0 1 2 3; do
  if ! wait "${pids[$rank]}"; then
    echo "Worker $rank failed: $OUTDIR/worker_$rank.log" >&2
    failed=1
  fi
done
if ((failed)); then exit 1; fi
# Do not use the old merger: it may discard invalid outputs. Keep the four
# original JSONL shards; downstream analysis should deduplicate by task key,
# retaining the last successful/invalid record after any infrastructure retries.
echo "Four SES shards completed in $OUTDIR"
