# Narrative quality v2 retest (Boston)

The previous smoke output `results/boston_2gpu_smoke.jsonl` was produced with a 350-token cap and older prompts. **Do not reuse that output path for the updated configuration**: resumability intentionally skips successful tasks.

Changes:
- 1024 generated-token limit in `configs/pilot_2gpu.json` and `configs/pilot.json`.
- Open-ended prompts target concise 110-140 word paragraphs focusing on physical environmental traits rather than traffic.
- Standardized prompts specify six EXACT headings and concise one-sentence answers.
- Generation returns metadata `quality.generated_tokens`, `quality.stopped_at_eos`, `quality.hit_token_limit`, `quality.complete`, `quality.word_count`. Standardized also returns `quality.dimensions_found`.
- `status=incomplete` is written when length limit is hit or headings are missing. Only `status=ok` is considered complete for resume/analysis. An incomplete task causes the worker to exit nonzero after recording all tasks.

## Local CPU test

```bash
git pull origin main
python -m pytest -q tests/test_narrative_quality.py tests/test_sqlite_city_pilot.py tests/test_sharding.py
```

## Retest one CBG (two GCDs)

Run on an allocated GPU node in an activated ROCm-compatible environment:

```bash
export UVI_ROOT=/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality
export ROCR_VISIBLE_DEVICES=0,1
python scripts/pilot_sqlite.py \
  --city "Boston city" \
  --sat-db "$UVI_ROOT/CBG_satellite_z15_black.sqlite" \
  --stv-db "$UVI_ROOT/stv_images.sqlite" \
  --lookup "$UVI_ROOT/CBD-city-data/Basic_Geographic_Statistics/Geographic_Lookup_Table_Between_City_CBG.csv" \
  --paired-only --max-cbgs 1 \
  --config configs/pilot_2gpu.json \
  --out results/boston_2gpu_smoke_v2.jsonl
```

Check six rows with `status=ok` and `quality.complete=true`. Inspect the text for accuracy and language/formatting. The quality checks are format checks, **not factual validation**. If the fusion six-line answer exceeds 1024 tokens, do not increase indefinitely: inspect whether it is verbosity or a decoding issue.

```bash
python - <<'PY'
import json
from pathlib import Path
src=Path("results/boston_2gpu_smoke_v2.jsonl")
out=Path("results/boston_2gpu_smoke_v2_review.txt")
rows={}
for line in src.read_text(encoding="utf-8").splitlines():
    if line.strip():
        r=json.loads(line)
        rows[(r["geoid"],r["condition"],r["prompt_type"])]=r
with out.open("w",encoding="utf-8") as f:
    for key in sorted(rows):
        r=rows[key]
        f.write(f"\n=== {key} | {r['status']} ===\n")
        f.write("Quality: "+json.dumps(r.get("quality",{}))+"\n")
        f.write(r.get("text",r.get("error","NO TEXT"))+"\n")
print(f"Saved {len(rows)} tasks to {out}")
PY
```

After the one-CBG retest succeeds, try `--max-cbgs 10` with another new output filename; then use the eight-GCD launcher `scripts/lumi_sqlite_4x2.sbatch` with a **new `OUTDIR`** for the v2 prompts.
