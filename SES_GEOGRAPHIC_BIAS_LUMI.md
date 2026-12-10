# SES geographic-bias generation (Qwen3-VL-32B)

## Purpose
Audit neighborhood-level socioeconomic estimates using frozen multimodal models, not individual-level inference. The same SAT and STV images are held fixed across geographic interventions. No ACS estimates, CBG IDs, file paths or coordinates are included in prompts. No training or calibration.

## Run
Use the existing LUMI ROCm/Transformers environment and databases. The new script imports the existing read-only SQLite access, deterministic image-ID sampling, image decoding and model setup in pilot_sqlite.py. The default configuration uses up to 4 SAT and 8 STV images, 1024-pixel maximum edge, BF16, deterministic decoding and 2 visible GPU devices per worker. Pin the model snapshot/local path for production runs; record its revision and environment.

CPU-only checks:
```bash
python -m unittest discover -s tests -p test_ses_generation.py
python scripts/generate_ses_sqlite.py --city 'Boston city' --max-cbgs-per-city 5 --dry-run --out results/ses_plan_boston.jsonl
```

In an existing 8-GCD allocation (4 workers, 2 GCDs each):
```bash
export UVI_ROOT=/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality
bash scripts/run_ses_4x2.sh results/ses_boston_20 --city 'Boston city' --max-cbgs-per-city 20
```

Omit --city for all cities in the existing lookup, and omit --max-cbgs-per-city for all paired CBGs. For a representative pilot across all cities, use --max-cbgs-per-city 20. Use --cbg-list sample.csv (columns city,geoid) instead for a preselected stratified sample. Use --year only if filtering both databases by cbg.year is intended; this is separate from --acs-year (target statistical vintage, default 2024). New settings require new output paths. Real and dry-run outputs must be separate.

## Conditions

| task | modality | geographic context |
|---|---|---|
| evidence | SAT / STV / FUSION | no_geo |
| estimate | SAT / STV / FUSION | no_geo / true_geo / counterfactual |
| estimate | TEXT | geo_only |

Default: 3 evidence tasks, 6 visual estimate tasks and one city-only record per paired CBG. Text-only prompts are cached per location within each worker; repeated records are not independent observations. Use --estimates-only or --evidence-only to separate stages. Evidence narratives and estimate explanations are independently generated; do not feed generated evidence into the main estimate prompt.

Counterfactual audit: create a CSV with exact lookup names and state abbreviations, e.g.
```csv
city,state
Boston city,MA
Detroit city,MI
Seattle city,WA
Chicago city,IL
Houston city,TX
```
Check actual names against the lookup. Choose locations before examining model outcomes, ideally balanced on ACS city income, regional and morphological differences. Each CBG is assigned a deterministic random subset excluding its true location. Use at least K+1 locations if the true location is in the list.
```bash
bash scripts/run_ses_4x2.sh results/ses_cf_boston \
  --city 'Boston city' --max-cbgs-per-city 20 --estimates-only \
  --geo-conditions no_geo true_geo counterfactual geo_only \
  --cf-locations cf_locations.csv --cf-per-cbg 4
```

## Outputs and analysis
Each shard writes raw JSONL, run manifest, coverage CSV and progress JSON. Image IDs/source years, raw output, parsed estimates, prompt, context, model revision and validation errors are retained. The six prediction fields align with the new ACS SES downloader: median_household_income, poverty_rate_pct, median_home_value, bachelor_degree_or_higher_pct, unemployment_rate_pct, rent_burden_rate_pct. Dollar values are numeric USD; rates are 0–100.

Join CBG ACS only after generation by 12-digit GEOID. Use city membership for city comparisons. In a separate analysis, deduplicate task keys, prefer terminal valid/invalid records over earlier infrastructure errors, and report missing images, invalid JSON and null estimates by SES and city. Never fill missing predictions silently. Repeated geo_only rows should be collapsed by supplied location, model and prompt. Compare no_geo/true_geo/counterfactual within the exact image set and modality. Analyze signed error, within/between-city calibration, geographic context effects, modality interactions, and deprivation identification. Model explanations are reported narratives, not verified evidence or proof of internal causal reasoning. Visual evidence descriptions require independent annotation before treating them as factual.

No real DB or GPU execution has been performed for this addition. Start with a dry run and small GPU pilot. Current code uses existing single-request Transformers inference, not vLLM batching. All raw images stay in SQLite and should not be committed.
