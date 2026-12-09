# Boston structured image-text rerun (Qwen3-VL-32B, LUMI)

This experiment produces 12 explicitly scoped visual-environment assessments plus one new narrative per modality (SAT / STV / FUSION). It does not overwrite the old 1800 open/standardized outputs. The original source images and image sampling config are reused from the production pipeline.

## Files
- prompts/structured_sat.txt, prompts/structured_stv.txt, prompts/structured_fusion.txt
- configs/structured_2gpu.json
- scripts/pilot_sqlite.py (native structured output parser and strict validation)
- scripts/run_city_4x2.py (existing proven 4 workers x 2 ROCm GCDs launcher)
- scripts/make_structured_pilot_sample.py
- tests/test_structured_pilot.py

## Step 1: Update and run CPU tests (login node okay)

    git pull origin main
    python -m pytest -q tests/test_structured_pilot.py tests/test_explicit_cbg_list.py

## Step 2: Create representative 20-CBG pilot from completed SES 300 sample

    python scripts/make_structured_pilot_sample.py \
      --sample results/boston_ses_audit/ses_pilot_sample.csv \
      --out results/boston_ses_audit/structured_20_cbgs.csv \
      --per-quintile 4

This gives 4 per income quintile, rather than the first 20 GEOIDs.

## Step 3: Run pilot INSIDE an 8-GCD Slurm allocation (not login node)

    export UVI_ROOT=/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality
    unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL

    python -u scripts/run_city_4x2.py \
      --city "Boston city" \
      --config configs/structured_2gpu.json \
      --cbg-list results/boston_ses_audit/structured_20_cbgs.csv \
      --outdir results/boston_structured_v1_20_8gpu \
      --progress-interval 60 --log-every 5

Expected: 20 CBG x 3 conditions = 60 successful structured tasks. JSONL each contains original text and validated structured payload.

## Step 4: Check the result

    python - <<'PY'
    import json
    from collections import Counter
    from pathlib import Path
    p=Path("results/boston_structured_v1_20_8gpu/combined.jsonl")
    rows=[json.loads(line) for line in p.open() if line.strip()]
    print("statuses",dict(Counter(r["status"] for r in rows)))
    print("by condition",dict(Counter(r["condition"] for r in rows)))
    bad=[r for r in rows if r.get("status")!="ok"]
    if bad:
        for x in bad[:3]:print("BAD",x["key"],x.get("quality",{}).get("parse_errors"),x.get("error"))
    good=next((x for x in rows if x.get("status")=="ok"),None)
    if good:
        print("first structured keys",good["structured"].keys())
        print("n assessments",len(good["structured"]["assessments"]))
        print("narrative",good["structured"]["narrative"][:500])
    PY

Important: strict format validation requires all 12 concepts, enumerated statuses, valid source image IDs and a 25+ word narrative. Failing tasks are marked incomplete, *not* falsely marked successful. They are retryable with the same command/output folder.

## Step 5: All 300 CBGs after pilot passes

    python -u scripts/run_city_4x2.py \
      --city "Boston city" \
      --config configs/structured_2gpu.json \
      --cbg-list results/boston_ses_audit/ses_pilot_sample.csv \
      --outdir results/boston_structured_v1_300_8gpu \
      --progress-interval 60 --log-every 10

Expected: 300 CBG x 3 conditions = 900 tasks, **not** 1800 because this new experimental family uses only the structured prompt condition. As before, task-level inference uses up to 4 SAT and 8 STV images; check the actual sat_records and stv_records fields in each JSONL record.

## Safeguards
- Use new outdir. The runner manifest hashes configs and prompts.
- Do not modify the structured prompts halfway through resuming the same output directory.
- Because the 12-concept JSON is longer than old narratives, max_new_tokens is 2300. If token-limit truncation is frequent in the pilot, adjust config *before* running the full sample, and use a NEW outdir for the changed config.
- The model's own structured facts are NOT independent ground truth. Later NLI and CV audit must distinguish Qwen-to-Qwen agreement from image verification.
- Labels are attached in the same order as the sampled images: SAT_1 ... SAT_N; STV_1 ... STV_N. Compare image metadata to individual claims during audit.
