# Boston text-to-text NLI pilot

This experiment **does not** regenerate Qwen3-VL narratives or verify image grounding. It compares existing SAT/STV descriptions to the existing FUSION text.

## Quick smoke tests (no GPUs/model)

    git pull origin main
    python -m pytest -q tests/test_boston_nli_audit.py

## Actual NLI audit: 200 source claims, top-3 candidates

Run from the project root on LUMI CPU / interactive allocation, with Python packages `torch`, `transformers`, `sentence-transformers`, `pandas`, `numpy` installed. The NLI model must be downloaded or already cached; LUMI may require offline preloading.

    python scripts/run_boston_nli_audit.py \
      --pairs results/boston_fusion_semantic_analysis/sentence_pairs.csv \
      --results results/boston_300_ses_v3_8gpu/combined.jsonl \
      --outdir results/boston_nli_200 \
      --max-claims 200 --top-k 3 --device cpu

Default model: `cross-encoder/nli-MiniLM2-L6-H768`; embeddings retrieval: `sentence-transformers/all-MiniLM-L6-v2`. On first use, both need model weights. Supply `--revision` with the actual pinned NLI commit SHA to freeze it. Report exact model revision from your installed cache for reproducibility. If embeddings are unavailable, `--lexical-only` uses Jaccard sentence retrieval. Without `--results`, the script can score only previous single matched sentences: this is a reduced-quality sensitivity condition and cannot assess whether some other Fusion sentence expresses the same fact.

For a pure CPU/no-model preparation sanity check, use `--prepare-only` (still may load the embedding retriever if `--results` is supplied; add `--lexical-only` to avoid all models). The preview mode produces `nli_candidates.csv` and `summary.json` but **no NLI scores**.

Results: `nli_pair_scores.csv` (both premise/hypothesis directions), `nli_claim_results.csv` (best candidate per source claim), `nli_cbg_metrics.csv` (CBG-level aggregation), `nli_by_ses.csv` (exploratory SES aggregates), `summary.json`.

Class scores are uncalibrated. Neutral or absence of matched sentence is not evidence that a visual attribute is absent; contradictory source/hypothesis text does not establish a hallucination. `source entails fusion` often indicates loss of specificity (e.g. 'parks' versus 'green spaces') but this is only an NLI candidate, not an automatic semantic fact. Small balanced sampling in `--max-claims 200` is for audit pipeline validation, **not population inference**.

Only move to complete-case CBG-level SES inference after using `--max-claims 0`, inspecting qualitative error modes, and quantifying robustness across thresholds, retrieval strategy and model checkpoints.
