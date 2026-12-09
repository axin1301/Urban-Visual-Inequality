# Boston NLI v3 — LUMI-only execution

v3 audits **existing** Qwen narratives from the Boston 300-CBG sample. No new image inference, no prompt change, no image-grounding truth claim. v3 is a new experiment: **do not reuse v1/v2 output directories**.

## Update and test

    git pull origin main
    python -m pytest -q tests/test_boston_nli_v3.py tests/test_boston_nli_v3_ses.py
    python -c "import pandas,numpy,torch,transformers,sentence_transformers"

## Pilot on LUMI (200 claims)

    python -u scripts/run_boston_nli_audit_v3.py \
      --pairs results/boston_fusion_semantic_analysis/sentence_pairs.csv \
      --results results/boston_300_ses_v3_8gpu/combined.jsonl \
      --outdir results/boston_nli_v3_200 \
      --max-claims 200 --top-k 5 --threshold 0.8 \
      --min-sim 0.55 --batch-size 16 --device cpu

## Full run after pilot inspection

    python -u scripts/run_boston_nli_audit_v3.py \
      --pairs results/boston_fusion_semantic_analysis/sentence_pairs.csv \
      --results results/boston_300_ses_v3_8gpu/combined.jsonl \
      --outdir results/boston_nli_v3_full \
      --max-claims 0 --top-k 5 --threshold 0.8 \
      --min-sim 0.55 --batch-size 16 --device cpu

The NLI checkpoint defaults to cross-encoder/nli-MiniLM2-L6-H768 and the retriever to sentence-transformers/all-MiniLM-L6-v2. These weights must be available on LUMI. When possible, pin the NLI revision with --revision; record the exact retriever revision and the package versions externally.

Use exactly the same command and output directory to resume; only completed claim IDs are skipped. The input/config fingerprint is checked. Do not have two processes writing the same directory. Files are flushed after each claim; a truncated last line must be repaired manually before restarting.

## What changed versus v2

1. **Negation and context guard**. Attempts to separate relevant clauses while preserving the original sentence in the output. A negative source atom, discarded negative clause, or contrastive/mixed context is recorded as scope_ambiguous, not automatically contradicted. This is intentionally conservative, and may abstain on some otherwise valid claims.
2. **Two-stage evidence**. Retrieval-stage labels are same_concept_candidates, related_concept_candidates, semantic_only_candidates, or no_candidate. A same-concept match can proceed despite cosine < 0.55; related concept matches still need the relevance threshold. An NLI label is a separate stage.
3. **All top-k candidates**. Strong supported entailment across eligible candidates takes precedence over a contradictory candidate. Qualified contradiction demands same concept, sufficiently high semantic similarity, both directions, no source/target scope hedging.
4. **CBG outputs**. Per source/concept/prompt/CBG: retrieval_coverage, entail_rate_all, and entail_given_retrieved (undefined when no claims retrieved). Keep missing and uncertain separate.

## Outputs

- claim_audit.jsonl: append-only task-level data (source, atom, all NLI candidate clauses, full scores, stage and scope reasons).
- claim_decisions.csv: one classification per source claim.
- candidate_nli_scores.csv: all top-k clauses with bidirectional NLI scores.
- cbg_nli_metrics.csv: source-conditioned CBG aggregation.
- ses_nli_summary.csv: descriptive SES group means.
- summary.json: completion, label counts, retrieval-stage and scope breakdown.

The selected source set should be about 2497 claims in full mode for the unchanged inputs, but verify selected_claims. A complete run has selected_claims=completed_claims.

## Cautions

The source texts and their original regex concepts may be wrong. This remains text-to-text audit, NOT independent visual verification. A claim marked scope_ambiguous is not an information omission. NLI softmax values are not calibrated truth probabilities. Selecting on source-mentions biases conditional denominators, and spatial autocorrelation remains unaddressed. The earlier Boston exploratory SES trends are not confirmatory.

## Separate retrieval-coverage versus NLI-support SES analysis

    python scripts/analyze_boston_nli_v3.py \
      --claims results/boston_nli_v3_full/claim_decisions.csv \
      --outdir results/boston_nli_v3_full_stats \
      --permutations 2000 --seed 42

This creates cbg_two_stage_metrics.csv and ses_two_stage_tests.csv. Distinguish:
- retrieval_rate: fraction of source claims with same/related concept found in Fusion top-k.
- supported_all_rate: fraction of all source claims with a directional NLI entailment label.
- supported_given_retrieved: conditional fraction among same/related retrieved source claims; undefined if denominator is zero.
- abstention_rate: proportion of source claims with ambiguous negation/context scope.

All are text-to-text and source-mention-conditioned, not image measures. Permutation tests ignore spatial autocorrelation.
