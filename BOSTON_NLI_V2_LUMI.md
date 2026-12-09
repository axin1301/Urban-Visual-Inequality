# Boston NLI v2: execute on LUMI

The script audits existing Qwen narratives. It does NOT run Qwen, change prompts, or access image pixels. v2 outputs must be kept separate from v1.

## Setup and smoke tests

    git pull origin main
    python -m pytest -q tests/test_boston_nli_v2.py
    python -c "import torch,transformers,sentence_transformers,pandas,numpy,statsmodels"

No 8-GPU allocation is needed. The NLI classification uses CPU by default; --device cuda may accelerate it on a supported single GPU. Hugging Face model weights need to be cached or network-accessible.

## Prepare-only smoke test (no ML downloads)

    python scripts/run_boston_nli_audit_v2.py \
      --pairs results/boston_fusion_semantic_analysis/sentence_pairs.csv \
      --results results/boston_300_ses_v3_8gpu/combined.jsonl \
      --outdir results/boston_nli_v2_prepare \
      --max-claims 200 --lexical-only --prepare-only

This generates atomic-clause candidates but no NLI scores. It cannot be resumed as an inference job in the same directory.

## NLI 200-claim pilot

    python -u scripts/run_boston_nli_audit_v2.py \
      --pairs results/boston_fusion_semantic_analysis/sentence_pairs.csv \
      --results results/boston_300_ses_v3_8gpu/combined.jsonl \
      --outdir results/boston_nli_v2_200 \
      --max-claims 200 --top-k 5 \
      --threshold 0.8 --min-sim 0.55 \
      --batch-size 16 --device cpu

Defaults:
- NLI cross-encoder/nli-MiniLM2-L6-H768; retrieval sentence-transformers/all-MiniLM-L6-v2.
- --max-claims 200 selects balanced concept/quintile source claims. This is a pipeline pilot, NOT a representative Boston SES estimate.
- --max-claims 0 audits all source claims, once the pilot is evaluated.
- --revision accepts a pinned Hugging Face NLI repository commit; record the retriever version separately.
- --lexical-only uses Jaccard score, which has a different scale from cosine: do not reuse default --min-sim 0.55 uncritically; threshold tuning is a sensitivity analysis.
- Do not compare output counts directly with the old v1 NLI: the clause splitting, top-k and refusal policy differ.

## Resume

The model is loaded once per invocation. After every source claim, a complete record is appended to claim_audit.jsonl. Restart the exact same command and same output directory after stopping the previous process; completed claim IDs are skipped. The audit_manifest.json prohibits changing model/sampling/input hashes in place.

## Statistical summary (exploratory only)

    python scripts/analyze_boston_nli_v2.py \
      --claims results/boston_nli_v2_200/claim_decisions.csv \
      --outdir results/boston_nli_v2_200_stats \
      --permutations 2000 --seed 42

Outputs:
- claim_decisions.csv: one decision per source concept claim.
- candidate_nli_scores.csv: all candidate clauses, retrieval scores, direction-specific NLI scores, uncertainty guards.
- cbg_nli_metrics.csv and ses_nli_summary.csv: source-conditioned CBG summaries.
- ses_trend_permutation.csv: descriptive SES trends and exploratory FDR-adjusted permutation p values.
- summary.json: counts.

Interpretation constraints: Low relevance returns insufficient_relevant_evidence, not omission. Tentative claims, public/private qualifiers, mixed sentence scope and low retrieval similarity cannot be forced into contradiction. Even high NLI entailment is text-to-text agreement, not image grounding. CBG permutation here does NOT solve spatial dependence or post-selection. A robust paper needs image evidence and spatial inference.
