# Boston SES-stratified 300-CBG pilot

Coverage audit found 560 lookup CBGs, 392 with valid ACS income, 389 with paired SAT/STV metadata and valid income. Sample file `results/boston_ses_audit/ses_pilot_sample.csv` contains 60 CBGs from each of five city-internal income quintiles. Counts are preliminary metadata-only and do not guarantee each image BLOB is readable.

The older `--max-cbgs 300` takes the first 300 eligible GEOIDs and is **NOT** SES-stratified. Always pass the sample through `--cbg-list`.

## Check sample before using GPUs

```bash
git pull origin main
export UVI_ROOT=/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality
python -m pytest -q tests/test_explicit_cbg_list.py
python scripts/run_city_4x2.py \
  --city "Boston city" \
  --cbg-list results/boston_ses_audit/ses_pilot_sample.csv \
  --outdir results/boston_300_ses_v3_8gpu \
  --dry-run
```

This dry run writes 1,800 `planned` tasks across four shards (unless some sampled CBG fails image-table existence checks). No GPUs are required. On the existing eight-GCD LUMI node, use a *different* directory for real inference:

```bash
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
python scripts/run_city_4x2.py \
  --city "Boston city" \
  --cbg-list results/boston_ses_audit/ses_pilot_sample.csv \
  --outdir results/boston_300_ses_v3_8gpu_real
```

Expected real output: 1,800 unique `status=ok` tasks for 300 CBGs. Four workers independently resume successful tasks in their shard files. A failed worker prevents the combined output from being written; inspect worker logs.

Review 168/560 CBGs without valid ACS income before claiming citywide representativeness. ACS is an independent SES attribute, not visible-environment ground truth. Quintiles were built from 392 ACS-valid CBGs (not from 389 paired CBGs). Research conclusions need image-validation, spatial coverage and sampling robustness checks.
