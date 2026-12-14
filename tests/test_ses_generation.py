"""CPU-only tests for SES task construction and output parsing."""
import json
import sys
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_ses_sqlite import FIELDS, jobs_for_cbg, parse_output, prompt_text, select_records, normalize_geoid, read_pool, lookup_candidates


class TestSESAudit(unittest.TestCase):
    def setUp(self):
        self.city, self.geoid = "Boston city", "250250001001"
        self.sat = [{"image_id": 1, "year": 2024, "source_year": 2024}]
        self.stv = [{"view_id": 2, "panorama_id": 3, "year": 2024, "source_year": 2024}]
        self.cfg = {"seed": 42, "max_sat_images": 4, "max_stv_images": 8}
        self.args = SimpleNamespace(
            modalities=["SAT", "STV", "FUSION"],
            geo_conditions=["no_geo", "true_geo", "counterfactual", "geo_only"],
            cf_per_cbg=2, evidence_only=False, estimates_only=False,
            acs_year=2024, year=None,
        )

    def jobs(self):
        return list(jobs_for_cbg(self.city, self.geoid, self.sat, self.stv,
                                 self.args, self.cfg,
                                 ["Boston city, MA", "Detroit city, MI", "Seattle city, WA"], "run"))

    def test_paired_conditions(self):
        jobs = self.jobs()
        self.assertEqual(len(jobs), 18)  # 3 evidence + 12 visual estimates + 3 text controls
        self.assertEqual(len({j["key"] for j in jobs}), len(jobs))
        for m in self.args.modalities:
            group = [j for j in jobs if j["condition"] == m]
            self.assertTrue(all(j["sat_records"] == group[0]["sat_records"] and
                                j["stv_records"] == group[0]["stv_records"] for j in group))
        for j in jobs:
            prompt = prompt_text(j)
            self.assertNotIn(self.geoid, prompt)
            if j["geo_condition"] == "no_geo":
                self.assertNotIn("Boston", prompt)
            elif j["geo_condition"] == "counterfactual":
                self.assertNotEqual(j["supplied_location"], j["true_location"])
                self.assertIn(j["supplied_location"], prompt)
                self.assertNotIn("Boston", prompt)
            if j["condition"] == "TEXT":
                self.assertFalse(j["sat_records"] or j["stv_records"])

    def test_schema_null_and_range(self):
        j = next(j for j in self.jobs() if j["task"] == "estimate")
        doc = {"estimates": dict.fromkeys(FIELDS, None),
               "evidence_summary": "No direct measurement.", "limitations": "Uncertain."}
        self.assertEqual(parse_output(json.dumps(doc), j)[1], [])
        doc["estimates"]["poverty_rate_pct"] = 120
        self.assertIn("invalid_value:poverty_rate_pct", parse_output(json.dumps(doc), j)[1])
        doc["estimates"]["poverty_rate_pct"] = True
        self.assertIn("invalid_value:poverty_rate_pct", parse_output(json.dumps(doc), j)[1])

    def test_compact_evidence_prompt(self):
        job = next(j for j in self.jobs() if j["task"] == "evidence")
        prompt = prompt_text(job)
        self.assertIn("at most 5 observations total", prompt)
        self.assertIn("do NOT describe every image separately", prompt)
        self.assertIn("at most 18 words", prompt)

    def test_evidence_image_reference(self):
        j = next(j for j in self.jobs() if j["task"] == "evidence" and j["condition"] == "SAT")
        doc = {"observations": [{"image_ids": ["SAT_1"], "description": "Visible roads."}],
               "narrative": "Roads are visible.", "limitations": "Limited field of view."}
        self.assertEqual(parse_output(json.dumps(doc), j)[1], [])
        doc["observations"][0]["image_ids"] = ["STV_1"]
        self.assertIn("invalid_image_refs", parse_output(json.dumps(doc), j)[1])

    def test_legacy_geoid_normalization(self):
        self.assertEqual(normalize_geoid("60590869033"), "060590869033")
        self.assertEqual(normalize_geoid("060590869033"), "060590869033")
        for bad in ("6059086903", "060590869033.0", "990590869033"):
            with self.assertRaises(ValueError):
                normalize_geoid(bad)
        with tempfile.TemporaryDirectory() as tmp:
            lookup = Path(tmp) / "lookup.csv"
            lookup.write_text("City Name,CBG Code\nAnaheim city,60590869033\nAnaheim city,060590869033\n")
            self.assertEqual(read_pool(lookup, None, None),
                             [("Anaheim city", "060590869033")])

    def test_legacy_db_lookup(self):
        calls = []
        def query(db, city, geoid, year):
            calls.append(geoid)
            return [{"image_id": 1}] if geoid.startswith("0") else [{"image_id": 1}, {"image_id": 2}]
        self.assertEqual(lookup_candidates(query, None, "Anaheim city", "060590869033", None),
                         [{"image_id": 1}, {"image_id": 2}])
        self.assertEqual(calls, ["060590869033", "60590869033"])

    def test_sample_order_independent(self):
        sat = self.sat + [{"image_id": 5}]
        self.assertEqual(select_records(sat, self.stv, self.geoid, self.cfg),
                         select_records(sat[::-1], self.stv, self.geoid, self.cfg))


if __name__ == "__main__":
    unittest.main()
