#!/usr/bin/env python3
"""Synthetic tests for ka_paired_bootstrap.py (stdlib only, no worker data).

Cases:
  T1 planted effect recovered: strong dose>ctrl recall difference with full
     alignment -> paired sentence-cluster CI excludes 0 (and CI-lo >= +.20),
     deterministically under a fixed seed; place verdict stays INCONCLUSIVE
     without --measurer (fail closed on unsupplied frozen legs).
  T2 Manski mirror of the recorded ka condition (KA_DOSE_READOUT_V1 D1000
     lab: dose 10/16 vs FS0 3/16 at coverage 57/100): s=1 delta bounds must
     reproduce [-.181, +.679] and include zero.
  T3 mismatched dump rejected: dropped token / count mismatch / threshold
     mismatch / --reps below floor all exit 2 with no verdict written.

Run: python3 reviews/20261226_night/test_ka_paired_bootstrap.py
(or: python3 -m pytest -q reviews/20261226_night/test_ka_paired_bootstrap.py)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
TOOL = Path(__file__).resolve().parent / "ka_paired_bootstrap.py"
THR = 0.5


def tok(sentence, place, cls, hit, segment="pʼ", ctx="intervocalic",
        vowel="ɑ", thr=THR, seed=11):
    return {
        "item_id": f"it_{sentence}", "sentence_id": sentence,
        "checkpoint": "synthetic", "arm": "synthetic", "gen_seed": seed,
        "prompt_id": f"pr_{sentence}", "place": place, "cls": cls,
        "segment": segment, "ctx": ctx, "following_vowel": vowel,
        "score": 0.9 if hit else 0.1, "thr": thr, "aligned": True,
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                            for r in rows), encoding="utf-8")


def run_tool(ctrl, dose, *extra):
    out = ctrl.parent / "verdict.json"
    cmd = [sys.executable, str(TOOL), str(ctrl), str(dose),
           "--out", str(out), *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    verdict = json.loads(out.read_text()) if out.exists() else None
    return proc, verdict


def planted_dumps(d):
    """64 aligned sentences; lab EJ dose 52/64 vs ctrl 8/64; vel 40 vs 6."""
    ctrl_rows, dose_rows = [], []
    for i in range(64):
        s = f"s{i:02d}"
        ctrl_rows.append(tok(s, "lab", "EJ", i < 8, "pʼ"))
        dose_rows.append(tok(s, "lab", "EJ", i < 52, "pʼ"))
        ctrl_rows.append(tok(s, "vel", "EJ", i < 6, "kʼ"))
        dose_rows.append(tok(s, "vel", "EJ", i < 40, "kʼ"))
        ctrl_rows.append(tok(s, "lab", "ASP", i < 2, "pʰ"))
        dose_rows.append(tok(s, "lab", "ASP", i < 2, "pʰ"))
    c, dd = d / "ctrl.jsonl", d / "dose.jsonl"
    write_jsonl(c, ctrl_rows)
    write_jsonl(dd, dose_rows)
    return c, dd


def test_t1_planted_effect_recovered():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        c, dd = planted_dumps(d)
        proc, v = run_tool(c, dd, "--reps", "2000", "--seed", "7")
        assert proc.returncode == 0, proc.stderr
        lab = v["places"]["lab"]["EJ_recall"]
        assert lab["rate_dose"] == 52 / 64 and lab["rate_ctrl"] == 8 / 64
        assert lab["delta_pt"] == round(44 / 64, 6)
        lo, hi = lab["delta_ci95"]
        assert lo > 0.20, lab["delta_ci95"]  # excludes 0 with margin
        assert hi > lo > 0
        assert v["places"]["lab"]["legs"]["recall_leg"] == "PASS"
        # Fail closed: no --measurer -> cannot PASS overall.
        assert v["places"]["lab"]["verdict"] == "INCONCLUSIVE"
        assert v["overall_verdict_lab_vel"] == "INCONCLUSIVE"
        assert v["params"]["cov"] == 1.0
        # Full coverage -> Manski bounds collapse onto the points.
        m = lab["manski"]["1.0"]
        assert m["m_dose"] == 0.0 and m["delta_includes_zero"] is False
        # Determinism: same seed -> identical CI.
        proc2, v2 = run_tool(c, dd, "--reps", "2000", "--seed", "7")
        assert proc2.returncode == 0
        assert v2["places"]["lab"]["EJ_recall"]["delta_ci95"] == [lo, hi]
        print(f"T1 PASS lab delta {lab['delta_pt']:+.4f} "
              f"CI95 [{lo:+.4f},{hi:+.4f}] (planted effect recovered)")


def test_t2_manski_mirrors_recorded_ka():
    """Reproduce D1000-vs-FS0 lab counts at cov .57; bounds must include 0."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        ctrl_rows, dose_rows = [], []
        for i in range(57):  # aligned sentences a00..a56
            s = f"a{i:02d}"
            # Every aligned sentence carries >=1 token, else it does not
            # exist in the dump's sentence universe (coverage denominator).
            ctrl_rows.append(tok(s, "lab", "VOI", False, "b"))
            dose_rows.append(tok(s, "lab", "VOI", False, "b"))
            if i < 16:  # 16 lab EJ tokens, 14 vel EJ tokens on first 14
                ctrl_rows.append(tok(s, "lab", "EJ", i < 3, "pʼ"))
                dose_rows.append(tok(s, "lab", "EJ", i < 10, "pʼ"))
            if i < 14:
                ctrl_rows.append(tok(s, "vel", "EJ", i < 1, "kʼ"))
                dose_rows.append(tok(s, "vel", "EJ", i < 7, "kʼ"))
        for i in range(43):  # unaligned sentences u00..u42
            s = f"u{i:02d}"
            row_c = {"item_id": f"it_{s}", "sentence_id": s,
                     "aligned": False, "reason": "no_viterbi_alignment"}
            ctrl_rows.append(row_c)
            dose_rows.append(dict(row_c))
        c, dd = d / "ctrl.jsonl", d / "dose.jsonl"
        write_jsonl(c, ctrl_rows)
        write_jsonl(dd, dose_rows)
        proc, v = run_tool(c, dd, "--reps", "2000", "--seed", "7")
        assert proc.returncode == 0, proc.stderr
        assert v["params"]["cov"] == 0.57
        lab = v["places"]["lab"]["EJ_recall"]
        assert (lab["k_dose"], lab["n"]) == (10, 16)
        assert (lab["k_ctrl"], lab["n"]) == (3, 16)
        m = lab["manski"]["1.0"]
        # Recorded ka_manski_bounds.py output: dose [.356,.786], delta [-.181,+.679].
        assert abs(m["dose_bounds"][0] - 0.356) < 1e-3, m
        assert abs(m["dose_bounds"][1] - 0.786) < 1e-3, m
        assert abs(m["delta_bounds"][0] - (-0.181)) < 1e-3, m
        assert abs(m["delta_bounds"][1] - 0.679) < 1e-3, m
        assert m["delta_includes_zero"] is True
        vel = v["places"]["vel"]["EJ_recall"]["manski"]["1.0"]
        assert abs(vel["delta_bounds"][0] - (-0.186)) < 1e-3, vel
        assert abs(vel["delta_bounds"][1] - 0.674) < 1e-3, vel
        assert vel["delta_includes_zero"] is True
        print(f"T2 PASS cov=0.57 lab Manski delta {m['delta_bounds']} "
              f"vel {vel['delta_bounds']} (both include 0, as recorded)")


def test_t3_mismatched_dump_rejected():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        c, dd = planted_dumps(d)
        dose_rows = [json.loads(l) for l in dd.read_text().splitlines()]

        def expect_reject(rows, label, *extra):
            bad = d / f"bad_{label}.jsonl"
            write_jsonl(bad, rows)
            out = d / "verdict.json"
            if out.exists():
                out.unlink()
            proc = subprocess.run(
                [sys.executable, str(TOOL), str(c), str(bad),
                 "--out", str(out), "--reps", "2000", *extra],
                capture_output=True, text=True)
            assert proc.returncode == 2, (label, proc.returncode, proc.stdout)
            assert not out.exists(), f"{label}: verdict written despite reject"
            assert "error" in proc.stderr, (label, proc.stderr)
            print(f"  reject[{label}]: {proc.stderr.strip()[:160]}")

        expect_reject(dose_rows[:-1], "dropped_token")
        expect_reject(dose_rows + [dose_rows[0]], "duplicated_token")
        shifted = [dict(r) for r in dose_rows]
        shifted[0] = dict(shifted[0], thr=0.9)
        expect_reject(shifted, "threshold_mismatch")
        renamed = [dict(r) for r in dose_rows]
        renamed[0] = dict(renamed[0], sentence_id="sXX")
        expect_reject(renamed, "renamed_sentence")
        # Too few bootstrap replicates is a usage rejection, not a silent clamp.
        proc = subprocess.run(
            [sys.executable, str(TOOL), str(c), str(dd), "--reps", "100"],
            capture_output=True, text=True)
        assert proc.returncode == 2 and "2000" in proc.stderr
        print("  reject[reps_floor]: --reps 100 < 2000 minimum")
        # Aggregate receipt (current ka_readout.py output shape) is rejected.
        agg = d / "agg.json"
        agg.write_text(json.dumps(
            {"coverage": 1.0, "lab": {"EJ": {"n": 16, "rate": 0.625}}}))
        proc = subprocess.run(
            [sys.executable, str(TOOL), str(agg), str(dd), "--reps", "2000"],
            capture_output=True, text=True)
        assert proc.returncode == 2 and "per-token" in proc.stderr, proc.stderr
        print("  reject[aggregate_receipt]: per-token dump required")
        print("T3 PASS mismatched dumps fail closed (exit 2, no verdict)")


if __name__ == "__main__":
    test_t1_planted_effect_recovered()
    test_t2_manski_mirrors_recorded_ka()
    test_t3_mismatched_dump_rejected()
    print("ALL PASS (3 synthetic cases)")

