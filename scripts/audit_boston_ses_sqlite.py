#!/usr/bin/env python3
"""Read-only Boston CBG imagery/ACS coverage audit and stratified SES pilot plan.

No image BLOBs, GPU, or model weights are accessed. Python standard library only.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_ROOT = Path("/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality")


def connection(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def city_geoids(path, city):
    pool = set()
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for col in ("City Name", "CBG Code"):
            if col not in (reader.fieldnames or ()):
                raise ValueError(f"{path}: missing {col!r}")
        for row in reader:
            if row["City Name"].strip() == city:
                geoid = row["CBG Code"].strip()
                if not (len(geoid) == 12 and geoid.isdigit()):
                    raise ValueError(f"Bad CBG GEOID {geoid!r} in lookup")
                pool.add(geoid)
    if not pool:
        raise ValueError(f"No CBG GEOIDs found for {city!r} in {path}")
    return sorted(pool)


def acs_income(path):
    mapping = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for col in ("geoid", "median_household_income"):
            if col not in (reader.fieldnames or ()):
                raise ValueError(f"{path}: missing {col!r}")
        for row in reader:
            geoid = row["geoid"].strip()
            if not (len(geoid) == 12 and geoid.isdigit()):
                raise ValueError(f"Invalid ACS GEOID {geoid!r}")
            if geoid in mapping:
                raise ValueError(f"Duplicate ACS geoid {geoid}")
            raw = row["median_household_income"].strip()
            try:
                income = float(raw)
            except ValueError:
                income = float("nan")
            if not math.isfinite(income) or income <= 0:
                income = None
            mapping[geoid] = {
                "median_household_income": income,
                "income_moe90": row.get("income_moe90", "").strip()
            }
    return mapping


def count_images(db_path, city, modality):
    counts = {}
    with connection(db_path) as db:
        if modality == "SAT":
            sql = """SELECT c.cbg_code, COUNT(DISTINCT c.image_id)
                     FROM cbg c
                     WHERE c.city_name=? AND c.status='ready'
                       AND EXISTS (SELECT 1 FROM images i WHERE i.image_id=c.image_id)
                     GROUP BY c.cbg_code"""
        else:
            sql = """SELECT c.cbg_code, COUNT(DISTINCT v.view_id)
                     FROM cbg c
                     JOIN view_cbg cv ON cv.cbg_id=c.cbg_id
                     JOIN views v ON v.view_id=cv.view_id
                     WHERE c.city_name=?
                       AND EXISTS (SELECT 1 FROM images i WHERE i.view_id=v.view_id)
                     GROUP BY c.cbg_code"""
        for geoid, count in db.execute(sql, (city,)):
            counts[str(geoid)] = int(count)
    return counts


def quintiles(rows):
    """Quintiles within complete ACS-valid city universe, not only paired imagery."""
    valid = sorted(
        (r for r in rows if r["median_household_income"] is not None),
        key=lambda r: (r["median_household_income"], r["geoid"])
    )
    n = len(valid)
    for idx, row in enumerate(valid):
        row["income_quintile"] = 1 + (idx * 5 // n) if n >= 5 else None


def select_pilot(rows, per_quintile, seed):
    selected = []
    eligible_by_q = {}
    for q in range(1, 6):
        group = [r for r in rows if r["income_quintile"] == q
                 and r["sat_images"] > 0 and r["stv_images"] > 0]
        eligible_by_q[str(q)] = len(group)
        # Reproducible pseudorandom order; not geographic dispersion optimized.
        rng = random.Random(int(hashlib.sha256(f"{seed}|Q{q}".encode()).hexdigest()[:16], 16))
        rng.shuffle(group)
        for row in group[:per_quintile]:
            selected.append({**row, "selection_seed": seed})
    return selected, eligible_by_q


def save_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit(city, lookup, acs, sat_db, stv_db, per_quintile, seed):
    geoids = city_geoids(lookup, city)
    incomes = acs_income(acs)
    sat = count_images(sat_db, city, "SAT")
    stv = count_images(stv_db, city, "STV")
    rows = []
    for geoid in geoids:
        record = incomes.get(geoid, {})
        row = {
            "city": city,
            "geoid": geoid,
            "median_household_income": record.get("median_household_income"),
            "income_moe90": record.get("income_moe90", ""),
            "income_quintile": None,
            "sat_images": sat.get(geoid, 0),
            "stv_images": stv.get(geoid, 0),
        }
        row["paired"] = int(row["sat_images"] > 0 and row["stv_images"] > 0)
        row["acs_valid"] = int(row["median_household_income"] is not None)
        rows.append(row)
    quintiles(rows)
    selected, eligible = select_pilot(rows, per_quintile, seed)
    summary = {
        "city": city, "city_cbgs_in_lookup": len(rows),
        "acs_records_total_file": len(incomes),
        "acs_matched_valid": sum(r["acs_valid"] for r in rows),
        "sat_cbgs": sum(r["sat_images"] > 0 for r in rows),
        "stv_cbgs": sum(r["stv_images"] > 0 for r in rows),
        "paired_cbgs": sum(r["paired"] for r in rows),
        "paired_with_valid_acs": sum(r["paired"] and r["acs_valid"] for r in rows),
        "per_quintile_requested": per_quintile,
        "eligible_paired_by_citywide_income_quintile": eligible,
        "selected_by_income_quintile": {
            str(q): sum(r["income_quintile"] == q for r in selected)
            for q in range(1, 6)
        },
        "selected_total": len(selected),
        "sampling_method": "Within each quintile, seed-controlled random sampling from paired CBGs; not spatially balanced.",
        "quintile_universe": "All lookup-defined Boston CBGs with valid ACS median household income.",
        "cautions": [
            "ACS values are independent socioeconomic labels, not visual ground truth.",
            "CBG imagery counts reflect distinct DB image/view IDs, not geographic coverage quality.",
            "Census lookup/ACS geographic vintages should be checked for comparability.",
            "Differences in paired coverage by SES may create selection bias.",
            "A 300-CBG quota is achieved only if each quintile has at least 60 paired CBGs."
        ],
    }
    by_income = []
    for q in range(1, 6):
        group = [r for r in rows if r["income_quintile"] == q]
        paired = sum(r["paired"] for r in group)
        by_income.append({
            "income_quintile": q,
            "acs_city_cbgs": len(group),
            "sat_cbgs": sum(r["sat_images"] > 0 for r in group),
            "stv_cbgs": sum(r["stv_images"] > 0 for r in group),
            "paired_cbgs": paired,
            "paired_rate": round(paired / len(group), 6) if group else "",
            "selected_cbgs": sum(r["income_quintile"] == q for r in selected),
        })
    return rows, selected, by_income, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="Boston city")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--sat-db", type=Path)
    parser.add_argument("--stv-db", type=Path)
    parser.add_argument("--lookup", type=Path)
    parser.add_argument("--acs", type=Path, required=True, help="2024 ACS 5-year Massachusetts BG CSV from fetch_acs.py")
    parser.add_argument("--per-quintile", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=Path, default=Path("results/boston_ses_audit"))
    args = parser.parse_args()
    if args.per_quintile < 0:
        parser.error("--per-quintile must be >= 0")
    sat_db = args.sat_db or args.data_root / "CBG_satellite_z15_black.sqlite"
    stv_db = args.stv_db or args.data_root / "stv_images.sqlite"
    lookup = args.lookup or args.data_root / "CBD-city-data/Basic_Geographic_Statistics/Geographic_Lookup_Table_Between_City_CBG.csv"
    for path in (sat_db, stv_db, lookup, args.acs):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")
    rows, selected, by_income, summary = audit(
        args.city, lookup, args.acs, sat_db, stv_db, args.per_quintile, args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)
    save_csv(args.outdir / "cbg_coverage.csv", rows, [
        "city", "geoid", "median_household_income", "income_moe90",
        "income_quintile", "sat_images", "stv_images", "paired", "acs_valid"])
    save_csv(args.outdir / "income_coverage.csv", by_income, [
        "income_quintile", "acs_city_cbgs", "sat_cbgs", "stv_cbgs",
        "paired_cbgs", "paired_rate", "selected_cbgs"])
    save_csv(args.outdir / "ses_pilot_sample.csv", selected, [
        "city", "geoid", "median_household_income", "income_moe90",
        "income_quintile", "sat_images", "stv_images", "paired", "acs_valid", "selection_seed"])
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Saved coverage, income coverage, sampled CBGs and summary to", args.outdir)


if __name__ == "__main__":
    main()
