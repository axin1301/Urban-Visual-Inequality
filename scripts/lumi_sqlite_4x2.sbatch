#!/bin/bash
#SBATCH --job-name=uvi-boston-4x2
#SBATCH --account=project_462001391
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# LUMI-G template. Verify account, partition, allocation, and container environment.
# Submit after: mkdir -p logs results; export UVI_ROOT=...; sbatch --export=ALL scripts/lumi_sqlite_4x2.sbatch
set -euo pipefail

: "${UVI_ROOT:?export UVI_ROOT=/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality}"
CITY="${CITY:-Boston city}"
OUTDIR="${OUTDIR:-results/boston_4x2}"
LOOKUP="${LOOKUP:-$UVI_ROOT/CBD-city-data/Basic_Geographic_Statistics/Geographic_Lookup_Table_Between_City_CBG.csv}"
mkdir -p "$OUTDIR"

# Must run within an activated ROCm-compatible torch/Transformers environment.
# One Slurm task with an eight-GCD allocation. Four explicitly isolated workers.
# Avoid CUDA_VISIBLE_DEVICES conflicting with ROCR_VISIBLE_DEVICES.
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL

python scripts/check_rocm.py
pids=()
for rank in 0 1 2 3; do
  first=$((2*rank))
  second=$((2*rank+1))
  touch "$OUTDIR/shard_${rank}.jsonl"  # preserve existing records on restart
  (
    export ROCR_VISIBLE_DEVICES="$first,$second"
    export OMP_NUM_THREADS=7
    export TOKENIZERS_PARALLELISM=false
    echo "worker=$rank ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES"
    extra_args=()
    if [[ -n "${MAX_CBGS:-}" ]]; then extra_args=(--max-cbgs "$MAX_CBGS"); fi
    python scripts/pilot_sqlite.py \
      --city "$CITY" \
      --sat-db "$UVI_ROOT/CBG_satellite_z15_black.sqlite" \
      --stv-db "$UVI_ROOT/stv_images.sqlite" \
      --lookup "$LOOKUP" \
      --paired-only \
      --num-shards 4 \
      --shard-id "$rank" \
      --config configs/pilot_2gpu.json \
      --out "$OUTDIR/shard_${rank}.jsonl" \
      "${extra_args[@]}"
  ) > "$OUTDIR/worker_${rank}.log" 2>&1 &
  pids+=("$!")
done

failed=0
for rank in 0 1 2 3; do
  if ! wait "${pids[$rank]}"; then
    echo "Worker $rank failed; see $OUTDIR/worker_${rank}.log" >&2
    failed=1
  fi
done
if ((failed)); then exit 1; fi

python scripts/merge_pilot_shards.py \
  --inputs "$OUTDIR"/shard_*.jsonl \
  --out "$OUTDIR/combined.jsonl"
