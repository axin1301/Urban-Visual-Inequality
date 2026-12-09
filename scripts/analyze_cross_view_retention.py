#!/usr/bin/env python3
"""Dependency-free, conservative lexical audit of SAT/STV/FUSION descriptions.

Flags are screening CANDIDATES, never ground-truth visual omissions or model bias.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

MODALITIES = ("SAT", "STV", "FUSION")
DIMENSIONS = ("Vegetation", "Built form", "Building condition", "Outdoor amenities",
              "Visible deterioration", "Variation across images")
CONCEPTS = {
    "trees": ("Vegetation", r"\b(?:trees?|tree\s+canop(?:y|ies)|canop(?:y|ies)|tree[- ]lined)\b"),
    "shrubs_hedges": ("Vegetation", r"\b(?:shrubs?|hedges?|shrubbery)\b"),
    "grass_lawns": ("Vegetation", r"\b(?:grass(?:y|land)?|lawns?)\b"),
    "green_space": ("Vegetation", r"\b(?:green\s+spaces?|open\s+green\s+(?:spaces?|areas?)|green\s+areas?|greenery)\b"),
    "parks": ("Outdoor amenities", r"\b(?:parks?|park[- ]like\s+(?:spaces?|areas?))\b"),
    "sports_fields": ("Outdoor amenities", r"\b(?:sports?\s+(?:fields?|facilities|complex(?:es)?)|athletic\s+(?:fields?|facilities)|soccer\s+fields?|baseball\s+diamonds?)\b"),
    "running_tracks": ("Outdoor amenities", r"\b(?:running\s+tracks?|athletic\s+tracks?)\b"),
    "playgrounds": ("Outdoor amenities", r"\b(?:playgrounds?|play\s+structures?|play\s+equipment)\b"),
    "seating": ("Outdoor amenities", r"\b(?:public\s+seating|park\s+benches?|benches?)\b"),
    "community_gardens": ("Outdoor amenities", r"\b(?:community\s+gardens?|garden\s+beds?)\b"),
    "facade_wear": ("Building condition", r"\b(?:peeling\s+paint|weathered\s+(?:siding|facades?|paint|trim)|faded\s+paint|damaged\s+(?:facades?|siding)|boarded[- ]up\s+windows?)\b"),
    "visible_building_damage": ("Visible deterioration", r"\b(?:broken\s+windows?|boarded[- ]up\s+windows?|peeling\s+paint|damaged\s+(?:siding|facades?|windows?))\b"),
    "pavement_cracks": ("Visible deterioration", r"\b(?:cracked\s+(?:sidewalks?|pavement|steps?)|sidewalk\s+cracks?|uneven\s+(?:sidewalks?|pavement)|potholes?)\b"),
    "overgrown_vegetation": ("Visible deterioration", r"\b(?:overgrown\s+(?:vegetation|weeds?|yards?|shrubs?|lawns?)|overgrowth|unkempt\s+(?:landscaping|yards?))\b"),
    "visible_litter": ("Visible deterioration", r"\b(?:litter|debris|scattered\s+trash)\b"),
    "vacant_lots": ("Built form", r"\b(?:vacant\s+lots?|empty\s+lots?|undeveloped\s+lots?)\b"),
}
COMPILED = {name: re.compile(pattern, re.I) for name, (_, pattern) in CONCEPTS.items()}
HEADING_RE = re.compile(r"(?m)^\s*([1-6])[.)]\s*([^:\n]+):\s*([^\n]*)")
NOT_ASSESSABLE_RE = re.compile(r"\bnot assessable\b|\bcannot (?:be )?assess(?:ed)?\b", re.I)
NEGATION_RE = re.compile(
    r"\b(?:no|not|without|lack(?:s|ing)?|absen(?:t|ce)|neither|cannot|can't|"
    r"not\s+(?:clearly\s+)?(?:visible|identifi(?:ed|able)|discernible)|"
    r"no\s+(?:clearly\s+)?(?:visible|distinct|dedicated|identifiable))\b", re.I)
HEDGE_RE = re.compile(
    r"\b(?:possible|possibly|potential|perhaps|likely|may|might|appears?\s+to|"
    r"what\s+appears?\s+to|suggest(?:s|ing)?|park[- ]like)\b", re.I)


def split_dimensions(text):
    chunks = HEADING_RE.findall(text or "")
    if len(chunks) != 6 or [(int(n), label.strip()) for n, label, _ in chunks] != list(enumerate(DIMENSIONS, 1)):
        return None
    if not all(value.strip() for _, _, value in chunks):
        return None
    return {label: value.strip() for _, label, value in chunks}


def evidence_status(text):
    s = (text or "").strip()
    if not s or NOT_ASSESSABLE_RE.fullmatch(s.rstrip(".")):
        return "not_assessable"
    if (re.search(r"\b(?:no|none|not)\b.{0,75}\b(?:visible|identified|identifiable|discernible|present|shown|observed)\b", s, re.I)
            or re.match(r"(?i)^no\b", s)):
        if len(re.split(r"[.;]", s)) == 1 and not re.search(r"\b(?:but|however|although)\b", s, re.I):
            return "not_observed_in_samples"
    return "described_or_mixed"


def concept_mentions(text):
    """Match simple lexical concepts with local negation and uncertainty guards."""
    found = {}
    if not text:
        return found
    for name, regex in COMPILED.items():
        labels = []
        for match in regex.finditer(text):
            preceding = text[max(0, match.start() - 115):match.start()]
            preceding = re.split(r"[.;\n]|\b(?:but|however|although|while|whereas)\b", preceding, flags=re.I)[-1]
            following = text[match.end():match.end() + 55]
            following = re.split(r"[.;\\n]|\\b(?:but|however|although|while|whereas)\\b", following, flags=re.I)[0]
            trailing_negation = re.match(
                r"(?i)^\\s*(?:are|is|were|was)?\\s*(?:not|never)\\s+"
                r"(?:clearly\\s+)?(?:visible|identified|identifiable|discernible|present|shown|observed)\\b",
                following)
            if NEGATION_RE.search(preceding) or trailing_negation:
                labels.append("negated")
            elif HEDGE_RE.search(preceding[-55:]) or HEDGE_RE.search(match.group(0)):
                labels.append("tentative")
            else:
                labels.append("affirmed")
        if labels:
            found[name] = ("affirmed" if "affirmed" in labels else
                           "tentative" if "tentative" in labels else "negated")
    return found


def load_rows(path):
    latest = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{number}") from exc
        if record.get("status") != "ok":
            continue
        ident = (record.get("city"), str(record.get("geoid")),
                 record.get("condition"), record.get("prompt_type"))
        if ident[2] in MODALITIES:
            latest[ident] = record
    return latest


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze(records):
    group_keys = sorted(set((city, geoid) for city, geoid, _, style in records if style == "standardized"))
    valid_groups, coverage, dimensions_out, candidate_out = [], [], [], []
    for city, geoid in group_keys:
        items = {m: records.get((city, geoid, m, "standardized")) for m in MODALITIES}
        if not all(items.values()):
            continue
        dims = {m: split_dimensions(items[m].get("text", "")) for m in MODALITIES}
        if not all(dims.values()):
            continue
        valid_groups.append((city, geoid))
        mentions = {m: {d: concept_mentions(dims[m][d]) for d in DIMENSIONS} for m in MODALITIES}
        for modality in MODALITIES:
            for dimension in DIMENSIONS:
                value = dims[modality][dimension]
                dimensions_out.append({
                    "city": city, "geoid": geoid, "modality": modality,
                    "dimension": dimension, "text_status": evidence_status(value),
                    "text": value,
                    "n_affirmed_lexical_concepts": sum(x == "affirmed" for x in mentions[modality][dimension].values()),
                    "n_tentative_lexical_concepts": sum(x == "tentative" for x in mentions[modality][dimension].values()),
                })
        fused_all = {name: [] for name in CONCEPTS}
        for dimension in DIMENSIONS:
            for name, status in mentions["FUSION"][dimension].items():
                fused_all[name].append((dimension, status))
        for source in ("SAT", "STV"):
            for dimension in DIMENSIONS:
                for name, source_status in mentions[source][dimension].items():
                    if source_status not in ("affirmed", "tentative"):
                        continue
                    f_same = mentions["FUSION"][dimension].get(name, "none")
                    other = [(d, s) for d, s in fused_all[name]
                             if d != dimension and s in ("affirmed", "tentative")]
                    if f_same in ("affirmed", "tentative"):
                        flag = "same_dimension_lexical_match"
                    elif other:
                        flag = "other_dimension_lexical_match"
                    else:
                        flag = "no_affirmative_lexical_match"
                    candidate_out.append({
                        "city": city, "geoid": geoid, "source": source,
                        "source_dimension": dimension, "concept": name,
                        "source_mention": source_status, "fusion_same_dimension": f_same,
                        "fusion_other_dimensions": "; ".join(d for d, _ in other),
                        "retention_flag": flag,
                        "source_text": dims[source][dimension],
                        "fusion_same_dimension_text": dims["FUSION"][dimension],
                    })
        coverage.append({"city": city, "geoid": geoid,
                         "sat_images": len(items["SAT"].get("sat_records", [])),
                         "stv_images": len(items["STV"].get("stv_records", []))})
    return valid_groups, coverage, dimensions_out, candidate_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if not args.results.is_file():
        parser.error(f"Input file not found: {args.results}")
    groups, coverage, dimensions, candidates = analyze(load_rows(args.results))
    if not groups:
        parser.error("No paired CBG has successful six-dimension standardized results for all three modalities")
    args.outdir.mkdir(parents=True, exist_ok=True)
    write_csv(args.outdir / "dimension_status.csv", dimensions,
              ["city", "geoid", "modality", "dimension", "text_status", "text",
               "n_affirmed_lexical_concepts", "n_tentative_lexical_concepts"])
    write_csv(args.outdir / "retention_candidates.csv", candidates,
              ["city", "geoid", "source", "source_dimension", "concept", "source_mention",
               "fusion_same_dimension", "fusion_other_dimensions", "retention_flag",
               "source_text", "fusion_same_dimension_text"])
    write_csv(args.outdir / "cbg_coverage.csv", coverage,
              ["city", "geoid", "sat_images", "stv_images"])
    statuses = Counter((r["modality"], r["dimension"], r["text_status"]) for r in dimensions)
    flags = Counter((r["source"], r["retention_flag"]) for r in candidates)
    summary = {
        "n_paired_cbgs": len(groups),
        "dimension_status_counts": [
            dict(modality=m, dimension=d, text_status=s, count=n)
            for (m, d, s), n in sorted(statuses.items())],
        "lexical_retention_candidate_counts": [
            dict(source=m, flag=f, count=n) for (m, f), n in sorted(flags.items())],
        "n_candidate_rows": len(candidates),
        "warnings": [
            "Lexical comparison only; not a validated image-grounded omission metric.",
            "Synonyms, hedges, negation scope, false positive mentions and paraphrases affect flags.",
            "No affirmative lexical match is a HUMAN REVIEW candidate, not proven absence or model bias.",
            "Not observed in sampled images does NOT imply absent from the CBG.",
            "Unequal SAT/STV image counts and coverage are not controlled.",
            "No socioeconomic status information is used by this script.",
        ],
    }
    (args.outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Analyzed {len(groups)} paired CBGs; {len(candidates)} concept mention comparisons")
    for (modality, flag), value in sorted(flags.items()):
        print(f"  {modality:3s} {flag:35s} {value}")
    print(f"Saved results to {args.outdir}")
    print("Caution: these are text-screening candidates, not validated omission rates.")


if __name__ == "__main__":
    main()
