"""Synthetic smoke test for residual_head_screen.py (Mac-only, CPU).

Generates fake FREECAP-style panels with KNOWN ground truth:
  planted: remaining-content signal (monotonic in remaining phones,
           dim 0) in L12 ONLY. Z/clock/EOS carry no matched signal.
           Expect L12 heads to recover and G1 to PASS.
  null:    the same signal in Z ONLY (acoustic ceiling). Plan taps
           are pure noise. Expect Z ceiling to work but G1 to FAIL
           (no plan lift over the Z ceiling) — no false pass.

Also unit-tests the prompt_speaker-crossing split and the
taps-census mode. Run: python3 this_file.py  (or under pytest).
No real data, no network, no GPU.
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments" / "r9" / "next" / "residual_head_screen.py"


def signal(rem):
    return 2.5 - 0.35 * np.minimum(rem, 10)


def make_panel(root, planted_tap, seed=12345, prefix=""): 
    rng = np.random.default_rng(seed)
    cell = Path(root) / "pt"
    (cell / "tf" / "probe").mkdir(parents=True)
    (cell / "ev").mkdir(parents=True)
    oracle_rows, manifest, traces = [], [], []
    dim = {"Z": 8, "L12": 16, "L20": 16, "EOS": 8}
    idx = 0
    for spk in range(8):
        for rep in range(4):
            fn = f"{prefix}syn_{idx:03d}"
            n_phones = [18, 24, 30][idx % 3]
            # bimodal rate: fast/slow items share Lsym -> matched strata
            # contain both complete and >=2-left frames at the same t.
            fpp = 2.0 if idx % 2 == 0 else 3.4
            D = int(round(n_phones * fpp))
            tail = int(rng.integers(8, 17))
            T = D + tail
            ends_codec = np.array(
                [int(round((k + 1) * (D - 1) / n_phones))
                 for k in range(n_phones)], dtype=np.int64)
            ends_rec = {str(k): int(e * 4 + 2) for k, e in enumerate(ends_codec)}
            t = np.arange(T)
            rem = n_phones - np.searchsorted(ends_codec, t, side="left")
            sig = signal(rem) + rng.normal(0, 0.35, T)
            taps = {}
            for name, d in dim.items():
                if name == "EOS":
                    a = rng.normal(0, 1, (T, d)).astype(np.float32)
                else:
                    a = rng.normal(0, 1, (T, 2, d)).astype(np.float32)
                    if name == planted_tap:
                        a[:, 0, 0] = sig.astype(np.float32)
                taps[name] = a
            steps = np.arange(T, dtype=np.int64)
            payload = {
                "Z": taps["Z"], "Z_steps": steps,
                "L12": taps["L12"], "L12_steps": steps,
                "L20": taps["L20"], "L20_steps": steps,
                "z_pre_eos": taps["EOS"], "z_steps": steps,
                "layers": np.array([12, 20], dtype=np.int64),
            }
            np.savez(cell / "tf" / "probe" / f"item_{idx:05d}.npz", **payload)
            manifest.append({
                "filename": fn, "speaker": f"{prefix}spk{spk}",
                "prompt_speaker": f"{prefix}pspk{spk}",
                "text": f"{prefix}synthetic text number {idx}",
                "ipa": f"syn{idx}",
            })
            traces.append({"filename": fn,
                           "eos": (-5 + rng.normal(0, 0.5, T)).tolist()})
            oracle_rows.append({
                "filename": fn,
                "nat_align": {"n_phones": n_phones,
                              "reached_idx": n_phones - 1,
                              "end_frame_by_phone": ends_rec}})
            idx += 1
    with open(cell / "ev" / "eval_manifest.jsonl", "w") as fh:
        for r in manifest:
            fh.write(json.dumps(r) + "\n")
    with open(cell / "ev" / "eos_traces.jsonl", "w") as fh:
        for r in traces:
            fh.write(json.dumps(r) + "\n")
    oracle_p = Path(root) / "oracle.json"
    oracle_p.write_text(json.dumps({"rows": oracle_rows}))
    return cell, oracle_p


def run_screen(cell, oracle_p, root, extra=()):
    out_p = Path(root) / "out.json"
    cmd = [sys.executable, str(SCRIPT), "--freecap", str(cell),
           "--oracle", str(oracle_p), "--out", str(out_p),
           "--n-bootstrap", "50", *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"screen rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}"
    return json.loads(out_p.read_text()), proc.stdout


def check_split_fields(res):
    split = res["split"]
    assert split.get("split_mode"), "split_mode missing"
    assert "speaker" in split["identity_fields"], split["identity_fields"]
    assert "prompt_speaker" in split["identity_fields"], split["identity_fields"]
    assert split["text_disjoint"] is True, split
    assert split["text_overlap_n"] == 0, split
    for f in ("speaker", "prompt_speaker"):
        tr = set(split["train_values"][f])
        te = set(split["test_values"][f])
        assert not (tr & te), f"{f} overlap: {tr & te}"
    assert res["gates"]["G2a"]["status"] == "NOT_TESTED"
    assert res["gates"]["G2b"]["status"] == "NOT_TESTED"
    for arm in ("clock_t_raw", "clock_t_lsym", "vad_energy_clock",
                "eos_logit_raw", "Z|mlp", "Z|ridge", "EOS|ridge", "EOS|mlp"):
        assert arm in res["primary_pt"]["arms"], f"missing arm {arm}"


def matched(res, arm):
    return res["primary_pt"]["arms"][arm]["primary_0_vs_ge2"]["auc_matched_t_lsym"]


def test_planted_l12_recovers_and_g1_passes():
    with tempfile.TemporaryDirectory() as td:
        cell, oracle_p = make_panel(td, planted_tap="L12")
        res, _ = run_screen(cell, oracle_p, td)
        check_split_fields(res)
        g1 = res["gates"]["G1"]
        print(f"PLANTED G1={g1['status']} best_plan={g1['best_plan_arm']} "
              f"auc={g1['best_plan_auc_matched']:.3f} lo95={g1['best_plan_lo95']:.3f} "
              f"best_base={g1['best_baseline_arm']}={g1['best_baseline_auc_matched']:.3f} "
              f"margin={g1['margin_over_best_baseline']:.3f}")
        assert g1["pass"] is True and g1["status"] == "PASS", g1
        assert g1["best_plan_arm"].startswith("L12"), g1
        assert g1["best_plan_auc_matched"] >= 0.80
        assert g1["best_plan_lo95"] >= 0.75
        assert g1["margin_over_best_baseline"] >= 0.15
        assert matched(res, "L12|ridge") >= 0.85, matched(res, "L12|ridge")
        assert matched(res, "Z|mlp") < 0.75, matched(res, "Z|mlp")
        shuf = [a for a in res["primary_pt"]["arms"] if a.startswith("shuffled|")]
        assert shuf and matched(res, shuf[0]) < 0.75, shuf
        # census mode on the same panel
        cen_p = Path(td) / "census.json"
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--freecap", str(cell),
             "--out", str(cen_p), "--taps-census-only"],
            capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        cen = json.loads(cen_p.read_text())
        assert cen["panels"]["primary"]["has_L12"] is True
        assert cen["panels"]["primary"]["has_Z"] is True
    print("PASS test_planted_l12_recovers_and_g1_passes")


def test_null_z_only_does_not_pass_g1():
    with tempfile.TemporaryDirectory() as td:
        cell, oracle_p = make_panel(td, planted_tap="Z")
        res, _ = run_screen(cell, oracle_p, td)
        check_split_fields(res)
        g1 = res["gates"]["G1"]
        print(f"NULL G1={g1['status']} best_plan={g1['best_plan_arm']} "
              f"auc={g1['best_plan_auc_matched']} "
              f"best_base={g1['best_baseline_arm']}={g1['best_baseline_auc_matched']} "
              f"margin={g1['margin_over_best_baseline']}")
        # the acoustic ceiling works (null is not trivially empty)...
        z_best = max(matched(res, "Z|ridge"), matched(res, "Z|mlp"))
        print(f"NULL Z-ceiling matched AUC={z_best:.3f}")
        assert z_best >= 0.80, z_best
        # ...but no plan head passes G1 (no lift over the ceiling)
        assert g1["pass"] is not True and g1["status"] == "FAIL", g1
        assert g1["margin_over_best_baseline"] < 0.15, g1
        assert matched(res, "L12|ridge") < 0.75, matched(res, "L12|ridge")
    print("PASS test_null_z_only_does_not_pass_g1")


def test_g2_transfer_paths_synthetic():
    """Exercise G2a (PT->AR) and G2b (TF->free) code paths on synthetic
    panels with the L12 signal planted everywhere."""
    with tempfile.TemporaryDirectory() as td:
        cell, oracle_p = make_panel(Path(td) / "pt_root", planted_tap="L12",
                                    prefix="pt_")
        ar_cell, ar_oracle = make_panel(Path(td) / "ar_root",
                                        planted_tap="L12", seed=999, prefix="ar_")
        tf_cell, tf_oracle = make_panel(Path(td) / "tf_root",
                                        planted_tap="L12", seed=777, prefix="tf_")
        out_p = Path(td) / "out.json"
        cmd = [sys.executable, str(SCRIPT), "--freecap", str(cell),
               "--oracle", str(oracle_p), "--out", str(out_p),
               "--n-bootstrap", "20",
               "--freecap-ar", str(ar_cell), "--oracle-ar", str(ar_oracle),
               "--freecap-tf", str(tf_cell), "--oracle-tf", str(tf_oracle)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
        res = json.loads(out_p.read_text())
        g2a, g2b = res["gates"]["G2a"], res["gates"]["G2b"]
        print(f"G2a={g2a['status']} carried={g2a.get('carried_arm')} "
              f"auc={g2a.get('carried_auc_matched')} | "
              f"G2b={g2b['status']} auc={g2b.get('carried_auc_matched')}")
        assert g2a["status"] == "PASS" and g2a["carried_auc_matched"] >= 0.75, g2a
        assert g2b["status"] == "PASS" and g2b["carried_auc_matched"] >= 0.75, g2b
        assert "DIAGNOSTIC ONLY" in g2b["status_scope"]
    print("PASS test_g2_transfer_paths_synthetic")


def test_split_prompt_speaker_crossing_and_missing_fields():
    spec = importlib.util.spec_from_file_location("rhs", SCRIPT)
    rhs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rhs)

    def item(fn, spk, pspk):
        return {"filename": fn, "text": f"text {fn}", "T": 10,
                "speaker_fields": {"speaker": spk, "prompt_speaker": pspk,
                                   "voice": None, "prompt_voice": None}}
    items = [item("a", "SA", "PX"), item("b", "SB", "PX"),  # share prompt -> same side
             item("c", "SC", "PY"), item("d", "SD", "PZ"),
             item("e", "SE", "PW"), item("f", "SF", "PV")]
    tr, te, info = rhs.build_disjoint_split(items)
    tr_fns = {it["filename"] for it in tr}
    te_fns = {it["filename"] for it in te}
    assert ("a" in tr_fns) == ("b" in tr_fns), (tr_fns, te_fns)  # prompt-linked together
    assert not ({it["speaker_fields"]["prompt_speaker"] for it in tr}
                & {it["speaker_fields"]["prompt_speaker"] for it in te})
    assert info["text_disjoint"] is True
    bare = [dict(it, speaker_fields={"speaker": None, "prompt_speaker": None,
                                     "voice": None, "prompt_voice": None})
            for it in items]
    try:
        rhs.build_disjoint_split(bare)
        raise AssertionError("missing identity fields must fail closed")
    except SystemExit as exc:
        assert "FAIL-CLOSED" in str(exc)
    print("PASS test_split_prompt_speaker_crossing_and_missing_fields")


def test_coverage_filter_excludes_truncated():
    """Neon fix: truncated items (coverage<0.999) never enter primary
    contrasts; an all-truncated test side fails closed."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("residual_head_screen", SCRIPT)
    scr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scr)

    def mk(cov, name):
        T = 12
        return {"filename": name, "speaker_fields": {"speaker": name},
                "text": name, "taps": {"Z": np.ones((T, 4), np.float32),
                                        "L12": np.ones((T, 4), np.float32)},
                "eos": None, "remaining": np.arange(T, 0, -1),
                "frac": np.linspace(1, 0, T), "lsym": 12,
                "coverage": cov, "T": T, "t": np.arange(T)}

    try:
        scr.evaluate_panel([mk(1.0, "tr")], [mk(0.5, "te")], {}, ["Z"])
        raise AssertionError("expected fail-closed on truncated test side")
    except SystemExit as exc:
        assert "coverage-complete" in str(exc), exc
    kept, dropped = scr.exclude_overlapping(
        [mk(1.0, "a"), mk(1.0, "b")], [mk(1.0, "a")])
    assert [it["filename"] for it in kept] == ["b"] and dropped == 1
    print("PASS test_coverage_filter_excludes_truncated")


if __name__ == "__main__":
    test_split_prompt_speaker_crossing_and_missing_fields()
    test_coverage_filter_excludes_truncated()
    test_planted_l12_recovers_and_g1_passes()
    test_null_z_only_does_not_pass_g1()
    test_g2_transfer_paths_synthetic()
    print("ALL SYNTHETIC TESTS PASS")
