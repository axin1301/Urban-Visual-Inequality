#!/usr/bin/env python3
"""Exploratory text-only SES x modality contrast and cautious semantic audit.

Input task_metrics.csv and sentence_pairs.csv. Does NOT regenerate multimodal
narratives, verify image grounding, or adjudicate natural-language entailment.
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

CONCEPTS = ["parks", "green_space", "visible_building_damage", "facade_wear", "visible_litter"]
SOURCES = ["SAT", "STV"]
STYLES = ["open", "standardized"]


def classify_semantics(row):
    previous = row.classification
    if previous == "same_concept_mentioned":
        return "shared_topic_not_verified_entailment"
    if previous == "no_concept_counterpart":
        return "no_lexical_concept_counterpart"
    if previous == "possible_generalization":
        return ("uncertain_source_to_broader_concept" if row.source_polarity == "tentative"
                else "candidate_concept_generalization")
    if previous == "possible_polarity_conflict":
        if row.source_polarity == "tentative":
            return "tentative_claim_vs_negative_claim"
        if row.concept == "parks" and re.search(
            r"\bpublic\b|\bdedicated\b|\bvisible\b", str(row.fusion_sentence), re.I
        ):
            return "possible_publicness_or_visibility_scope_shift"
        if re.search(r"\b(?:though|although|however|while|but)\b",
                     str(row.fusion_sentence), re.I):
            return "mixed_qualifiers_needs_entailment_test"
        return "candidate_polarity_disagreement_not_verified"
    return "unclassified"


def prepare_metrics(metrics):
    m = metrics.copy()
    m["geoid"] = m["geoid"].astype(str).str.zfill(12)
    required = {"geoid", "condition", "prompt_type", "income_quintile",
                "word_count", "stv_image_count"}
    if not required.issubset(m.columns):
        raise ValueError(f"Missing columns: {sorted(required-set(m.columns))}")
    if m.duplicated(["geoid", "condition", "prompt_type"]).any():
        raise ValueError("Duplicated GEOID x condition x prompt results")
    cbgs = m.groupby("geoid").size()
    m = m[m.geoid.isin(cbgs[cbgs == 6].index)].copy()
    if m.empty:
        raise ValueError("No complete six-condition CBGs")
    if not (m.groupby("geoid").income_quintile.nunique() == 1).all():
        raise ValueError("Contradictory SES quintiles in one CBG")
    return m


def make_contrasts(metrics):
    rows = []
    for style in STYLES:
        sub = metrics[metrics.prompt_type == style]
        for source in SOURCES:
            for concept in CONCEPTS:
                outcome = f"mentioned_{concept}"
                if outcome not in sub:
                    continue
                pv = sub.pivot(index="geoid", columns="condition", values=outcome)
                wc = sub.pivot(index="geoid", columns="condition", values="word_count")
                stv = sub[sub.condition == "STV"].set_index("geoid").stv_image_count
                q = sub.groupby("geoid").income_quintile.first()
                tab = pd.DataFrame({
                    "geoid": pv.index, "quintile": q,
                    "source_positive": pv[source], "fusion_positive": pv["FUSION"],
                    "difference": pv["FUSION"] - pv[source],
                    "word_delta": wc["FUSION"] - wc[source],
                    "stv_images": stv
                }).dropna()
                for r in tab.itertuples():
                    rows.append(dict(
                        geoid=r.geoid, quintile=int(r.quintile),
                        source=source, prompt_type=style, concept=concept,
                        source_positive=int(r.source_positive),
                        fusion_positive=int(r.fusion_positive),
                        difference=int(r.difference),
                        word_delta=float(r.word_delta),
                        stv_images=int(r.stv_images)
                    ))
    return pd.DataFrame(rows)


def estimate_trends(contrast):
    results = []
    for (source, style, concept), g in contrast.groupby(
        ["source", "prompt_type", "concept"]
    ):
        q = g.quintile.astype(float).to_numpy()
        y = g.difference.to_numpy(dtype=float)
        unadj = sm.OLS(y, sm.add_constant(pd.DataFrame({
            "income_step": q - 3
        }))).fit(cov_type="HC3")
        # Exploratory sensitivity, NOT a valid adjustment for all confounding.
        # Word length may be a mediator of the modality effect.
        X2 = pd.DataFrame({
            "income_step": q - 3,
            "word_delta_centered": (g.word_delta - g.word_delta.mean()).to_numpy()/50,
            "stv_images_centered": (g.stv_images - g.stv_images.mean()).to_numpy()
        })
        adj = sm.OLS(y, sm.add_constant(X2)).fit(cov_type="HC3")
        q1, q5 = g[g.quintile == 1], g[g.quintile == 5]
        results.append(dict(
            source=source, prompt_type=style, concept=concept, n_cbgs=len(g),
            q1_mean=float(q1.difference.mean()), q5_mean=float(q5.difference.mean()),
            q5_minus_q1=float(q5.difference.mean()-q1.difference.mean()),
            ses_step_coef=float(unadj.params["income_step"]),
            ci_low=float(unadj.conf_int().loc["income_step",0]),
            ci_high=float(unadj.conf_int().loc["income_step",1]),
            p_unadjusted=float(unadj.pvalues["income_step"]),
            adjusted_ses_step_coef=float(adj.params["income_step"]),
            adjusted_ci_low=float(adj.conf_int().loc["income_step",0]),
            adjusted_ci_high=float(adj.conf_int().loc["income_step",1]),
            adjusted_p=float(adj.pvalues["income_step"]),
            q1_source_positive=int(q1.source_positive.sum()),
            q5_source_positive=int(q5.source_positive.sum())
        ))
    result = pd.DataFrame(results)
    if not result.empty:
        result["bh_fdr_q"] = multipletests(result.p_unadjusted, method="fdr_bh")[1]
        result["adjusted_bh_fdr_q"] = multipletests(result.adjusted_p,method="fdr_bh")[1]
    return result


def write_narrative(outdir, metrics, sentence_pairs, refined, trends):
    top = trends.sort_values("p_unadjusted").head(8)
    significant = trends[trends.bh_fdr_q < .05]
    lines = [
        "# Boston 300 CBG: Revised cross-view narrative (exploratory)", "",
        "## Research question", "",
        "Do socioeconomic gradients in the **language describing urban environments** "
        "vary when the same CBG is viewed via SAT, STV, or FUSION? "
        "This is a text-level study, not a validated image-grounding analysis.", "",
        "## Sample", "",
        f"- {metrics.geoid.nunique()} six-condition complete CBGs; "
        f"{len(metrics)} task-level narratives.",
        f"- {len(sentence_pairs)} source sentence–concept entries. CBG, not sentence, "
        "is the unit of SES inference.", "",
        "## Semantic audit", "",
        "The original lexical flags are screening candidates, NOT entailment. "
        "Tentative park assertions and publicness/visibility scope qualifiers "
        "are now separated from apparent polarity disagreements.", ""
    ]
    for label, count in refined.refined_classification.value_counts().items():
        lines.append(f"- {label}: {count} ({100*count/len(refined):.1f}%).")
    lines += ["", "## SES × modality paired contrast", "",
        "For each CBG and concept, Δ = I(FUSION mentions concept) − "
        "I(source mentions concept). Regress Δ on numeric income quintile "
        "with HC3 intervals. The **20-test family is exploratory and selected "
        "after inspecting previous Boston results**; BH q-values are NOT "
        "confirmatory error control. Length difference and STV image count "
        "are sensitivity controls, not sufficient causal adjustments.", "",
        "| Source | Prompt | Concept | Q5−Q1 change in Δ (pp) | "
        "SES step (pp) | Raw p | Exploratory BH q | Adjusted p |",
        "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in top.itertuples():
        lines.append(
            f"| {r.source} | {r.prompt_type} | {r.concept} | "
            f"{100*r.q5_minus_q1:+.1f} | {100*r.ses_step_coef:+.2f} | "
            f"{r.p_unadjusted:.3g} | {r.bh_fdr_q:.3g} | {r.adjusted_p:.3g} |"
        )
    lines += ["", f"Exploratory BH q < .05 in selected 20 tests: **{len(significant)}**. "
              "Do not interpret these post hoc q-values as confirmed discoveries.", "",
              "## Interpretation", "",
              "1. Source-to-fusion language changes, but textual overlap is neither "
              "ground truth nor visual accuracy.",
              "2. Park → green-space generalization frequently follows tentative "
              "source claims; publicness is not established by greenery.",
              "3. Deterioration appearing in fusion may be introduced by STV, "
              "not lost from SAT.",
              "4. SAT/STV image counts differ, and SES-linked visual coverage, "
              "season and spatial dependence remain unresolved.",
              "5. HC3 CIs are not spatially robust. A calibrated NLI judge and "
              "independent CV/image evidence are future steps.", ""]
    (outdir/"revised_narrative.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-metrics",type=Path,required=True)
    p.add_argument("--sentence-pairs",type=Path,required=True)
    p.add_argument("--outdir",type=Path,required=True)
    a=p.parse_args()
    a.outdir.mkdir(parents=True,exist_ok=True)
    metrics=prepare_metrics(pd.read_csv(a.task_metrics,dtype={"geoid":str}))
    pairs=pd.read_csv(a.sentence_pairs,dtype={"geoid":str}).fillna(
        {"source_sentence":"","fusion_sentence":""})
    pairs["refined_classification"]=pairs.apply(classify_semantics,axis=1)
    pairs.to_csv(a.outdir/"sentence_pairs_refined.csv",index=False)
    (pairs.groupby(["income_quintile","source","prompt_type","concept",
                    "refined_classification"])
          .agg(n_sentence_claims=("geoid","size"),n_cbgs=("geoid","nunique"))
          .reset_index().to_csv(a.outdir/"semantic_by_ses.csv",index=False))
    contrasts=make_contrasts(metrics)
    contrasts.to_csv(a.outdir/"paired_concept_differences.csv",index=False)
    trends=estimate_trends(contrasts)
    trends.to_csv(a.outdir/"interaction_tests.csv",index=False)
    write_narrative(a.outdir,metrics,pairs,pairs,trends)
    report={
        "n_cbgs":int(metrics.geoid.nunique()),"task_rows":len(metrics),
        "sentence_claims":len(pairs),"n_interaction_tests":len(trends),
        "n_exploratory_bh_q_below_005":int((trends.bh_fdr_q<.05).sum()),
        "semantic_counts":pairs.refined_classification.value_counts().to_dict(),
        "warning":"Text-only heuristic audit; not image grounding nor verified entailment. "
                  "Tests selected after previous inspection; q-values are exploratory."
    }
    (a.outdir/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
