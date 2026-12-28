"""Tests for census_amharic.py (pure stdlib, run by explicit path).

Run: python3 -m pytest -q reviews/20261228_cont/acquisition2/test_census_amharic.py
Fixture rows (fixture_amharic.jsonl, built from explicit codepoints):
  r0 spkA train: U+1240(Q1) U+1248(QW lab1) U+1328(CH1) U+1320(TH1) U+1325(TH6)
  r1 spkA train: U+1245(Q6) U+124D(QW lab6) U+132D(CH6) U+1329(CH2)
                 U+1247(Q8) U+132F(CH8)
  r2 spkB test:  U+1240 x2 (Q1)  U+1328 x2 (CH1), concatenated
  r3 spkB test:  "hello " U+1320(TH1) U+135D(combining)
Expected: Q tokens 5 (order1=3, order6=1, order8=1; rows 3; speakers 2),
QW tokens 2 (lab1=1, lab6=1; rows 2; speakers 1),
CH tokens 6 (order1=3, order6=1, order2=1, order8=1; rows 3; speakers 2),
TH tokens 3 (order1=2, order6=1), combining U+135D=1, rows=4, speakers=2.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "census_amharic.py"
FIXTURE = HERE / "fixture_amharic.jsonl"


def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args],
                          capture_output=True, text=True, encoding="utf-8")


class TestCensusAmharic(unittest.TestCase):
    def census(self):
        res = run_cli(str(FIXTURE))
        self.assertEqual(res.returncode, 0, res.stderr)
        return json.loads(res.stdout), res.stdout

    def test_known_counts(self):
        out, _ = self.census()
        self.assertEqual(out["rows_total"], 4)
        self.assertEqual(out["speakers_total"], 2)
        q = out["focus_series"]["Q"]
        self.assertEqual(q["tokens"], 5)
        self.assertEqual(q["rows"], 3)
        self.assertEqual(q["speaker_count"], 2)
        self.assertEqual(q["per_order"]["1"]["tokens"], 3)
        self.assertEqual(q["per_order"]["6"]["tokens"], 1)
        self.assertEqual(q["order8_tokens"], 1)
        qw = out["focus_series"]["QW"]
        self.assertEqual(qw["tokens"], 2)
        self.assertEqual(qw["per_order"]["lab1"]["tokens"], 1)
        self.assertEqual(qw["per_order"]["lab6"]["tokens"], 1)
        self.assertEqual(qw["speaker_count"], 1)
        ch = out["focus_series"]["CH"]
        self.assertEqual(ch["tokens"], 6)
        self.assertEqual(ch["rows"], 3)
        self.assertEqual(ch["per_order"]["1"]["tokens"], 3)
        self.assertEqual(ch["per_order"]["6"]["tokens"], 1)
        self.assertEqual(ch["per_order"]["2"]["tokens"], 1)
        self.assertEqual(ch["order8_tokens"], 1)
        th = out["arbitrated_order1_order6"]["TH"]
        self.assertEqual(th["order1"]["tokens"], 2)
        self.assertEqual(th["order6"]["tokens"], 1)
        arb_q = out["arbitrated_order1_order6"]["Q"]
        self.assertEqual(arb_q["order1"]["tokens"], 3)
        self.assertEqual(arb_q["order6"]["tokens"], 1)
        arb_qw = out["arbitrated_order1_order6"]["QW"]
        self.assertEqual(arb_qw["order1"]["tokens"], 1)
        self.assertEqual(arb_qw["order6"]["tokens"], 1)
        self.assertEqual(out["combining_mark_counts"], {"U+135D": 1})
        # per-order-split spot check: Q order1 in test = row r2 only (2 tok)
        self.assertEqual(
            q["per_order_split"]["1"]["test"]["tokens"], 2)
        self.assertEqual(
            q["per_order_split"]["1"]["train"]["tokens"], 1)

    def test_missing_path_fails_closed(self):
        res = run_cli(str(HERE / "does_not_exist_pool.jsonl"))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("BLOCKED-absent", res.stderr)
        self.assertNotIn("rows_total", res.stdout)

    def test_deterministic_two_runs_identical(self):
        _, out1 = self.census()
        _, out2 = self.census()
        self.assertEqual(out1, out2)


if __name__ == "__main__":
    unittest.main()
