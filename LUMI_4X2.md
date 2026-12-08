# LUMI: 4 independent Qwen3-VL-32B workers × 2 GCDs

LUMI-G has four MI250X modules per full node. Each MI250X exposes two independently addressable 64-GB GCDs. We launch four **independent Python processes**, each seeing exactly two GCDs via `ROCR_VISIBLE_DEVICES`. Each process loads its own copy of `Qwen/Qwen3-VL-32B-Instruct` with Transformers `device_map=auto`. This is **model layer sharding inside a worker**, not tensor parallel and not vLLM.

This topology has **not** been validated on your allocated node. Two cards do not present one contiguous 128-GB GPU: weights, activations, visual tokens and device-to-device transfers must fit separately. CPU offloading under `device_map=auto` might be slow: inspect `model.hf_device_map`, GPU memory and throughput. Start with one worker.

## Stage A — one worker, two GPUs

Inside a real LUMI GPU allocation with 2 visible GCDs (ROCm-enabled PyTorch already installed):

```bash
export UVI_ROOT=/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality
export ROCR_VISIBLE_DEVICES=0,1
python scripts/check_rocm.py
python scripts/pilot_sqlite.py \
  --city "Boston city" \
  --sat-db "$UVI_ROOT/CBG_satellite_z15_black.sqlite" \
  --stv-db "$UVI_ROOT/stv_images.sqlite" \
  --lookup "$UVI_ROOT/CBD-city-data/Basic_Geographic_Statistics/Geographic_Lookup_Table_Between_City_CBG.csv" \
  --paired-only \
  --num-shards 1 --shard-id 0 --max-cbgs 1 \
  --config configs/pilot_2gpu.json \
  --out results/boston_2gpu_smoke.jsonl
```

Look for six `status=ok` records for a paired CBG. Watch GPU memory; a worker may fail with OOM or unsupported ROCm kernels. Avoid running on a login node. Each process must see *exactly* two GPUs (the new config validates this).

## Stage B — 8 GPUs, four workers

Only after Stage A succeeds:

```bash
git pull origin main
mkdir -p logs results
export UVI_ROOT=/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality
sbatch --export=ALL scripts/lumi_sqlite_4x2.sbatch
```

The sbatch script asks for 1 node and 8 GCDs in `standard-g`, and starts 4 isolated worker processes. Each worker uses a stable SHA256 assignment of GEOID to shard (0..3), so all six outputs of a CBG stay together and no CBG belongs to two workers.

```text
Worker 0: ROCR_VISIBLE_DEVICES=0,1 -> shard_0.jsonl
Worker 1: ROCR_VISIBLE_DEVICES=2,3 -> shard_1.jsonl
Worker 2: ROCR_VISIBLE_DEVICES=4,5 -> shard_2.jsonl
Worker 3: ROCR_VISIBLE_DEVICES=6,7 -> shard_3.jsonl
```

Output folder `results/boston_4x2/` includes separate worker logs and shard JSONLs, plus `combined.jsonl` after successful completion. The merging script detects cross-shard overlaps, collapses repeat entries from retries and prefers successful outputs. A repeated Slurm job resumes completed per-shard tasks, without concurrent writes to the same file. **Do not run two Slurm jobs writing to the same output folder simultaneously.** For separate tests use `OUTDIR` or remove old test files after backing them up.

To run a smaller 20-eligible-CBG batch across all workers, use:

```bash
MAX_CBGS=20 OUTDIR=results/boston_4x2_test sbatch --export=ALL,MAX_CBGS,OUTDIR scripts/lumi_sqlite_4x2.sbatch
```

The `--max-cbgs` limit is applied to the same *first 20 eligible CBGs* before assigning workers, not to 20 per worker. If only a few of these hash into one shard, that worker may finish early.

## Analyze merged output

```bash
python scripts/fetch_acs.py --year 2024 --states 25 --out data/acs_ma_2024.csv
python scripts/analyze_city_pilot.py \
  --results results/boston_4x2/combined.jsonl \
  --acs data/acs_ma_2024.csv \
  --out results/boston_analysis
```

The current analysis is an exploratory descriptive + ACS-join pipeline. Text embedding and strong visual inequality tests are not yet implemented as publication-ready analyses.

## Warnings and validation

- No empirical speed-up has been measured. Four copies of a 32B model may compete for host RAM, I/O bandwidth, and CPU bandwidth.
- LUMI allocations and `standard-g` restrictions vary; confirm the requested node and 56 CPU cores are appropriate.
- `ROCR_VISIBLE_DEVICES` explicitly restricts each process, consistent with published LUMI device-binding guidance. Some jobs/containers additionally set HIP/CUDA device masks; the launcher clears conflicting masks.
- The script does not use vLLM and does not assume ROCm flash attention support.
- Multi-image Qwen3-VL implementation, auto-sharding, the chosen Torch/Transformers versions and 32B memory use must be tested on your system.
- If the requested compute nodes can only access the SQLite DBs on a shared filesystem, four read-only connections are safe at the SQLite level, though the filesystem may become a bottleneck.
