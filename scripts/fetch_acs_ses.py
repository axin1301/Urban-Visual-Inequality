#!/usr/bin/env python3
"""Download ACS 5-year SES and audit variables for existing city/CBG lookup.

City rows are official Census places (summary level 160), not aggregates of CBGs.
CBG rows are whole block groups (summary level 150), not clipped to city limits.
All estimate/MOE fields of the requested detailed tables are retained.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TABLES = {
    "B19013": "Median household income",
    "B17001": "Poverty status by sex and age",
    "B15003": "Educational attainment (age 25+)",
    "B23025": "Employment status (age 16+)",
    "B25077": "Median owner-occupied home value",
    "B25070": "Gross rent as percentage of household income",
    "B01003": "Total population",
    "B11001": "Households by household type",
    "B03002": "Hispanic origin by race",
    "B01001": "Sex by age",
    "B19001": "Household income distribution",
    "B25003": "Housing tenure",
    "B25002": "Housing occupancy",
    "B25024": "Units in structure",
    "B25034": "Year structure built",
    "B08201": "Household size by vehicles available",
    "B22010": "SNAP receipt by disability status",
    "B25014": "Tenure by occupants per room",
}


def atomic_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def normalize_id(series, width, label):
    values = series.astype("string").str.strip()
    # CSVs sometimes lose a leading zero when exported from a spreadsheet.
    ok = values.str.fullmatch(r"\d{1," + str(width) + r"}").fillna(False)
    if not ok.all():
        raise ValueError(f"Invalid {label}: {values[~ok].head().tolist()}")
    return values.str.zfill(width)


def read_lookup(path, cities, geoid_column):
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    required = {"City Name", "CBG Code"}
    if not required.issubset(df.columns):
        raise ValueError(f"Lookup needs columns {sorted(required)}; found {list(df.columns)}")
    df["city"] = df["City Name"].astype("string").str.strip()
    if cities:
        missing = set(cities) - set(df["city"].dropna())
        if missing:
            raise ValueError(f"Unknown --city names: {sorted(missing)}")
        df = df[df["city"].isin(cities)].copy()
    if df.empty or df["city"].isna().any() or df["city"].eq("").any():
        raise ValueError("Lookup contains no selected rows or empty city names.")
    df["geoid"] = normalize_id(df["CBG Code"], 12, "CBG GEOID")
    df["state"] = df["geoid"].str[:2]
    col = geoid_column or next((c for c in ("City GEOID", "city_geoid") if c in df), None)
    if col:
        if col not in df:
            raise ValueError(f"City GEOID column not found: {col}")
        vals = df[col].astype("string").str.strip().str.replace(r"^1600000US", "", regex=True)
        df["city_geoid"] = normalize_id(vals, 7, "place GEOID")
        if not df["city_geoid"].str[:2].eq(df["state"]).all():
            raise ValueError("City GEOID state and CBG state disagree; inspect lookup.")
    else:
        df["city_geoid"] = ""
    return df[["city", "state", "city_geoid", "geoid"]].drop_duplicates()


def make_session():
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def get_json(session, url, key, params, label):
    # Never expose the URL or exception text, which could contain the API key.
    try:
        resp = session.get(url, params={**params, "key": key}, timeout=(20, 240))
    except requests.RequestException:
        raise RuntimeError(f"Census connection failed: {label}. Check outbound HTTPS/proxy.") from None
    if not resp.ok:
        body = resp.text.replace(key, "[REDACTED]")[:500]
        raise RuntimeError(f"Census HTTP {resp.status_code}: {label}; {body}")
    try:
        return resp.json()
    except ValueError:
        raise RuntimeError(f"Non-JSON Census response: {label}; HTTP {resp.status_code}.") from None


def get_fields(session, base, key):
    fields, dictionary = [], []
    for table in TABLES:
        info = get_json(session, f"{base}/groups/{table}.json", key, {}, table)
        variables = info.get("variables", {})
        names = sorted(v for v in variables if re.fullmatch(table + r"_\d{3}[EM]", v))
        if not names or any(v[:-1] + ("M" if v.endswith("E") else "E") not in names for v in names):
            raise RuntimeError(f"Missing estimate/MOE pairs in metadata for {table}")
        fields.extend(names)
        for v in names:
            dictionary.append({"variable": v, "table": table, "table_description": TABLES[table],
                               "label": variables[v].get("label", ""),
                               "concept": variables[v].get("concept", "")})
    return fields, pd.DataFrame(dictionary)


def download_level(session, base, key, state, level, fields, wanted, cache_dir):
    """Reuse completed state/level data; filter CBGs by lookup before storing."""
    geography = ["state", "county", "tract", "block group"] if level == "cbg" else ["state", "place"]
    fingerprint = hashlib.sha256(json.dumps([fields, sorted(wanted) if wanted is not None else None]).encode()).hexdigest()[:16]
    cache = cache_dir / f"{level}_{state}_{fingerprint}.csv"
    if cache.exists():
        print(f"Resume: {level} state {state}", flush=True)
        return pd.read_csv(cache, dtype=str, keep_default_na=False)
    params = {"for": "block group:*", "in": f"state:{state} county:* tract:*"} if level == "cbg" else {
        "for": "place:*", "in": f"state:{state}"}
    result = None
    # Census API limit: 50 requested variables per call. NAME + 48 is safe.
    for i in range(0, len(fields), 48):
        batch = fields[i:i + 48]
        label = f"{level} state {state}, variables {i + 1}-{i + len(batch)}"
        rows = get_json(session, base, key, {**params, "get": ",".join(["NAME"] + batch)}, label)
        if not isinstance(rows, list) or len(rows) < 2 or not isinstance(rows[0], list):
            raise RuntimeError(f"Unexpected/empty Census response: {label}")
        chunk = pd.DataFrame(rows[1:], columns=rows[0], dtype=str)
        if not set(geography + ["NAME"] + batch).issubset(chunk):
            raise RuntimeError(f"Missing columns: {label}")
        chunk["geoid"] = chunk[geography].agg("".join, axis=1)
        if not chunk["geoid"].str.fullmatch(r"\d{12}" if level == "cbg" else r"\d{7}").all():
            raise ValueError(f"Invalid returned GEOID: {label}")
        if wanted is not None:
            chunk = chunk[chunk["geoid"].isin(wanted)]
        chunk = chunk.set_index("geoid", verify_integrity=True).sort_index()
        if result is None:
            result = chunk[["NAME"] + geography + batch]
        else:
            if not result.index.equals(chunk.index):
                raise RuntimeError(f"Census returned inconsistent geography sets: {label}")
            result = pd.concat([result, chunk[batch]], axis=1)
        print(f"{label}: {len(chunk)} retained rows", flush=True)
    result = result.reset_index()
    atomic_csv(result, cache)
    return result


def resolve_places(lookup, places):
    """Use known place FIPS if present, otherwise exact Census place name within state."""
    lookup = lookup.copy()
    places = places.copy()
    places["_short"] = places["NAME"].str.split(",", n=1).str[0].str.strip().str.casefold()
    places["_full"] = places["NAME"].str.strip().str.casefold()
    for (city, state, place_id), group in lookup.groupby(["city", "state", "city_geoid"], sort=False):
        candidates = places[places["state"].eq(state)]
        if place_id:
            candidates = candidates[candidates["geoid"].eq(place_id)]
        else:
            name = city.strip().casefold()
            candidates = candidates[candidates["_short"].eq(name) | candidates["_full"].eq(name)]
        if len(candidates) != 1:
            raise ValueError(f"Cannot uniquely match Census place {city!r} in state {state}: "
                             f"{candidates[['geoid', 'NAME']].to_dict('records')}. "
                             "Add a 7-digit City GEOID column or pass --city-geoid-column.")
        lookup.loc[group.index, "city_geoid"] = candidates.iloc[0]["geoid"]
    if lookup.groupby("city_geoid")["city"].nunique().gt(1).any():
        raise ValueError("Multiple lookup city names resolve to the same place; normalize aliases.")
    return lookup.drop_duplicates()


def derive(frame, fields):
    """Nonnegative count/dollar fields; raw Census special codes remain in raw CSVs."""
    df = frame.copy()
    numeric = df[fields].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.mask(numeric < 0)
    df[fields] = numeric
    derived = {}

    def add_direct(name, table, cell=1):
        key = f"{table}_{cell:03d}"
        derived[name] = numeric[key + "E"]
        derived[name + "_moe90"] = numeric[key + "M"]

    def cells(table, ids, suffix):
        return [f"{table}_{i:03d}{suffix}" for i in ids]

    def count(table, ids):
        return numeric[cells(table, ids, "E")].sum(axis=1, min_count=len(ids))

    def moe(table, ids):
        return np.sqrt(numeric[cells(table, ids, "M")].pow(2).sum(axis=1, min_count=len(ids)))

    def ratio(name, table, numerator, denominator):
        n, d = count(table, numerator), count(table, denominator)
        nm, dm = moe(table, numerator), moe(table, denominator)
        p = (n / d.where(d > 0)).where(n.le(d))
        # Census approximate proportion MOE: subset formula, plus fallback.
        rad = nm.pow(2) - p.pow(2) * dm.pow(2)
        fallback = nm.pow(2) + p.pow(2) * dm.pow(2)
        derived[name] = 100 * p
        derived[name + "_moe90"] = 100 * np.sqrt(rad.where(rad >= 0, fallback)) / d.where(d > 0)

    add_direct("median_household_income", "B19013")
    add_direct("median_home_value", "B25077")
    add_direct("total_population", "B01003")
    add_direct("total_households", "B11001")
    add_direct("poverty_universe", "B17001")
    add_direct("population_below_poverty", "B17001", 2)
    ratio("poverty_rate_pct", "B17001", [2], [1])
    ratio("bachelor_degree_or_higher_pct", "B15003", list(range(22, 26)), [1])
    ratio("unemployment_rate_pct", "B23025", [5], [3])
    ratio("rent_burden_rate_pct", "B25070", list(range(7, 11)), list(range(2, 11)))
    ratio("severe_rent_burden_rate_pct", "B25070", [10], list(range(2, 11)))
    ratio("homeownership_rate_pct", "B25003", [2], [1])
    ratio("housing_vacancy_rate_pct", "B25002", [3], [1])
    ratio("no_vehicle_rate_pct", "B08201", [2], [1])
    ratio("snap_receipt_rate_pct", "B22010", [2], [1])
    ratio("housing_crowding_rate_pct", "B25014", [5, 6, 7, 11, 12, 13], [1])
    ratio("hispanic_pct", "B03002", [12], [1])
    ratio("non_hispanic_white_alone_pct", "B03002", [3], [1])
    ratio("non_hispanic_black_alone_pct", "B03002", [4], [1])
    ratio("non_hispanic_asian_alone_pct", "B03002", [6], [1])
    derived["income_moe90"] = derived["median_household_income_moe90"]  # existing script compatibility
    return pd.concat([df, pd.DataFrame(derived, index=df.index)], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--lookup", type=Path, required=True, help="Existing City Name / CBG Code CSV")
    p.add_argument("--city", nargs="+", help="Exact lookup city names; omit for all cities")
    p.add_argument("--city-geoid-column", help="Optional column with official 7-digit place GEOID")
    p.add_argument("--out", type=Path, required=True, help="Output directory (year-specific)")
    p.add_argument("--allow-missing-cbgs", action="store_true", help="Retain unmatched CBG rows with missing data")
    args = p.parse_args()
    key = os.getenv("CENSUS_API_KEY", "").strip()
    if not key:
        p.error("Export CENSUS_API_KEY before running; do not put the key in code.")
    lookup = read_lookup(args.lookup, args.city, args.city_geoid_column)
    args.out.mkdir(parents=True, exist_ok=True)
    base = f"https://api.census.gov/data/{args.year}/acs/acs5"
    session = make_session()
    fields, dictionary = get_fields(session, base, key)
    atomic_csv(dictionary, args.out / "acs_variable_dictionary.csv")
    cache = args.out / ".cache" / str(args.year)
    cbg_parts, place_parts = [], []
    for state, group in lookup.groupby("state", sort=True):
        cbg_parts.append(download_level(session, base, key, state, "cbg", fields, set(group["geoid"]), cache))
        place_parts.append(download_level(session, base, key, state, "place", fields, None, cache))
    cbg_raw = pd.concat(cbg_parts, ignore_index=True)
    place_all = pd.concat(place_parts, ignore_index=True)
    membership = resolve_places(lookup, place_all)
    place_raw = place_all[place_all["geoid"].isin(membership["city_geoid"])].copy()
    place_names = membership[["city_geoid", "city"]].drop_duplicates()
    place_raw = place_raw.rename(columns={"geoid": "city_geoid"}).merge(
        place_names, on="city_geoid", validate="one_to_one")
    missing = membership[~membership["geoid"].isin(cbg_raw["geoid"])]
    atomic_csv(membership, args.out / "city_cbg_membership.csv")
    atomic_csv(missing, args.out / "missing_cbgs.csv")
    if len(missing) and not args.allow_missing_cbgs:
        raise RuntimeError(f"{len(missing)} city-CBG memberships absent in ACS {args.year}. "
                           "See missing_cbgs.csv; check geography vintage or use --allow-missing-cbgs.")
    # Unique national CBG table plus separate membership prevents duplicate GEOID joins.
    cbg_raw = membership[["geoid"]].drop_duplicates().merge(cbg_raw, on="geoid", how="left", validate="one_to_one")
    cbg_raw["acs_year"] = args.year
    place_raw["acs_year"] = args.year
    atomic_csv(cbg_raw, args.out / "cbg_acs_raw.csv")
    atomic_csv(place_raw, args.out / "city_acs_raw.csv")
    cbg = derive(cbg_raw, fields)
    cities = derive(place_raw, fields)
    atomic_csv(cbg, args.out / "cbg_acs.csv")
    atomic_csv(cities, args.out / "city_acs.csv")
    joined = membership.merge(cbg.drop(columns=["state"]), on="geoid", how="left", validate="many_to_one")
    atomic_csv(joined, args.out / "city_cbg_acs.csv")
    for city_id, group in joined.groupby("city_geoid", sort=True):
        name = group["city"].iloc[0]
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        directory = args.out / "cities" / f"{city_id}_{slug}"
        atomic_csv(group, directory / "cbg_acs.csv")
        atomic_csv(cities[cities["city_geoid"].eq(city_id)], directory / "city_acs.csv")
    coverage = membership.assign(acs_found=membership["geoid"].isin(cbg_parts_to_ids(cbg_parts)))
    coverage = coverage.groupby(["city_geoid", "city"], as_index=False).agg(
        lookup_cbgs=("geoid", "size"), acs_cbgs=("acs_found", "sum"))
    atomic_csv(coverage, args.out / "coverage.csv")
    atomic_json({
        "acs_year": args.year, "period": f"{args.year-4}-{args.year}", "dataset": "acs/acs5",
        "source": base, "tables": TABLES, "cities": len(cities), "unique_cbgs": len(cbg),
        "city_cbg_memberships": len(membership), "missing_memberships": len(missing),
        "rates": "percent (0-100); MOEs in percentage points, 90% approximate; raw E/M retained separately",
        "city_geography": "official Census place, not MSA or sum of CBGs",
        "cbg_geography": "whole block group, membership per supplied lookup",
    }, args.out / "metadata.json")
    print(f"Saved {len(cities)} cities, {len(cbg)} unique CBGs to {args.out}", flush=True)


def cbg_parts_to_ids(parts):
    return set().union(*(set(part["geoid"]) for part in parts))


if __name__ == "__main__":
    main()
