# UPB - Neon High review #6b (2026-12-17, read-only) - tests and gate calibration

Independent review, NOT approval. Read actual source. Read-only. First line: confirm END OF INPUT marker + file count (4 files). Classify MEASURED vs HYPOTHESIS. Verdict per question.

Context: eos_repair.py was hardened after review #6a (SHA 3470929d...). New two-level paired gate: premature=early+empty; coverage floors judged>=30 unique/regime + labelled_share>=0.50 + pooled unique>=80 else INCONCLUSIVE; pooled premature point<=0.03 and CP95 upper<=0.08; per-regime premature point<=0.05 and CP95 lower<=0.02 and paired non-regression (McNemar); never gates; pathological Δgood>=+0.10 McNemar p<0.05, healthy Δgood>=-0.02; bias-only pooled single shift grid -3..+4 (shift ADDED to logits, verified in eos_replay.stop_frame) must pass safety gates and refit must beat it by Δgood>=+0.02 else USE_BIAS_ONLY. Smoke: B3 fit2 validate verdict INCONCLUSIVE (unique 29/28/26 <30, shares 0.47/0.45 <0.50, pooled unique 58 <80, pooled premature CP-upper 10.5% >8%) though free-running confirmation passed (PV caps 0, FR Δ+0.0035).
Screen evidence across checkpoints: B3 multi-regime refit PASS free-running; PT refit breaks unseen-language FR (+0.13 PER); DE healthy refit harms (+0.04).

QUESTIONS
Q1 (tests): Do tests/test_eos_repair.py tests actually pin the Neon #6a defects (each blocking item has a failing-before regression)? Name untested code paths that could silently produce wrong gates.
Q2 (gate calibration): Are the numeric thresholds (30/80 floors, 0.03/0.08 pooled, 0.05/CP-lower per regime, Δgood margins, bias +0.02) principled for judged n=20..120 with clustered repeat seeds? Propose adjustments with numbers if needed. Should INCONCLUSIVE permit export when free-running confirm receipt passes (two-stage), or must offline PASS precede export always?
Q3 (coverage contract): judged>=15 unique + share>=0.50 for covered_languages; held-out-language guardrail judged>=20; duration p05-p95 recording — sufficient given PT->FR blowup had judged FR items in FIT (regime present but language unseen-in-fit)? Is held-out-from-fit (not just held-out-from-checkpoint) the right requirement?
Q4 (verdict): SHIP (Experimental->Stable candidate) / SHIP-WITH-FIXES / DO-NOT-SHIP for tool+tests+docs as a package.

END OF INPUT MARKER AT THE VERY END. Confirm in line 1.

===== FILE 1 tests: tests/test_eos_repair.py =====
"""Pure tests for experiments/prosody/eos_repair.py (the gated D1 EOS repair tool).

Synthetic dumps/items/heads only.  Torch is used only inside the explicitly
guarded end-to-end tests (head files, the fit-tool subprocess, export proof);
the pure core (filtering, gates, presentation, command builders, receipts)
needs numpy + stdlib only.  Run: python3 -m pytest -q tests/test_eos_repair.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody import eos_repair as er

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "experiments/prosody/eos_repair.py"
FPS = 12.5


def _row(judged, never=0, early=0, late=0, good=0, empty=0):
    assert judged == never + early + late + good + empty
    r = {"n": judged, "judged": judged, "never": never, "early": early,
         "late": late, "good": good, "empty": empty,
         "rejected": 0, "censored": 0, "ambiguous": 0}
    for k in ("never", "early", "late", "good", "empty"):
        r[k + "_rate"] = round(r[k] / judged, 4) if judged else None
    return r


def _logits(kind, n=25):
    if kind == "good":      # first fire frame 13 -> 1.04 s (end 1.0-1.08): good
        return [-2.0] * 13 + [0.0] * (n - 13)
    if kind == "never":
        return [-2.0] * n
    if kind == "early":     # fire frame 2 -> 0.16 s
        return [-2.0] * 2 + [0.0] * (n - 2)
    if kind == "late":      # orig crossing frame 22 -> 1.76 s > end_max+0.6
        return [-2.0] * 13 + [-1.5] * 9 + [0.0] * (n - 22)
    raise ValueError(kind)


def _make_dump(tmp_path, name, specs, meta=True):
    """specs: list of dicts filename/language/speaker/ipa/kind[/logits]/seed."""
    dump = tmp_path / name
    (dump / "dump").mkdir(parents=True)
    index = []
    for i, s in enumerate(specs):
        logits = np.asarray(s.get("logits") or _logits(s.get("kind", "good")), dtype="float32")
        z = np.zeros((len(logits), 4), dtype="float32")
        z[:, 0] = logits  # head w=[1,0,0,0], b=0 reproduces the dumped logits
        fn = f"dump/{i:05d}.npz"
        np.savez(dump / fn, z=z, logit=logits)
        index.append({"condition": "upb_true_cfg2", "filename": s["filename"],
                      "seed": s.get("seed", 11), "language": s["language"],
                      "speaker": s["speaker"], "ipa": s["ipa"],
                      "frames": len(logits), "file": fn,
                      "wav_file": f"wav/{s['filename']}.wav"})
    (dump / "dump_index.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in index), encoding="utf-8")
    if meta:
        (dump / "eos_dump.json").write_text(json.dumps({
            "schema": "upb-eos-dump/1", "status": "COMPLETE", "trajectories": len(specs),
            "effective_config": {"cfg": [2.0]},
            "checkpoint": {"sha256": "cafe" * 16, "weights": "ema", "step": 500}}),
            encoding="utf-8")
    return dump


def _items(specs, split="fit"):
    out = []
    for s in specs:
        out.append({"id": f"upb_true_cfg2|{s['filename']}|{s.get('seed', 11)}",
                    "split": s.get("split", split), "language": s["language"],
                    "speaker": s["speaker"], "group": "head_silenced_dump",
                    "censored_at": None, "end_min": 1.0, "end_max": 1.08,
                    "reject": None})
    return out


def _write_items(tmp_path, specs, name="items.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in _items(specs)), encoding="utf-8")
    return p


def _specs_plan(plan):
    """plan: [(kind, split[, seed])] -> specs whose speakers hash (split_of)
    to the requested split, so adapter.join(verify_split=True) passes."""
    specs, used, i = [], set(), 0
    for entry in plan:
        kind, split = entry[0], entry[1]
        seed = entry[2] if len(entry) > 2 else 11
        while True:
            spk = f"spk{i}"
            i += 1
            if spk not in used and er._mirror_split_of("fr", spk) == split:
                break
        used.add(spk)
        n = len(specs)
        specs.append({"filename": f"f{n}", "language": "fr", "speaker": spk,
                      "ipa": f"ipa{n}", "kind": kind, "split": split, "seed": seed})
    return specs


def _write_head(path, weight=(1.0, 0.0, 0.0, 0.0), bias=0.0):
    torch = pytest.importorskip("torch")
    torch.save({"weight": torch.tensor([weight], dtype=torch.float32),
                "bias": torch.tensor([bias], dtype=torch.float32)}, str(path))
    return path


def _run_cli(args, cwd=REPO):
    return subprocess.run([sys.executable, str(SCRIPT)] + [str(a) for a in args],
                          cwd=cwd, capture_output=True, text=True, timeout=300)


# --------------------------------------------------------------- import / help

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import eos_repair; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_cli_help_all_subcommands():
    top = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=REPO,
                         capture_output=True, text=True, timeout=60)
    assert top.returncode == 0, top.stderr
    for mode in ("diagnose", "fit", "validate", "export", "pipeline", "label", "dump", "extract-head"):
        assert mode in top.stdout
    expect = {
        "diagnose": ("--dump", "--regime", "--items", "--head", "--out"),
        "fit": ("--items", "--head", "--out-dir", "--l2", "--neg-rejected"),  # neg-rejected via help text? checked below
        "validate": ("--head-refit", "--allow-unjudged-regime", "--out", "--regime-pathological", "--head-orig"),
        "export": ("--checkpoint", "--out-dir", "--head-refit", "--weights", "--override-validate-fail", "--validate-receipt", "--fit-receipt"),
        "pipeline": ("--items", "--out-dir", "--weights"),
        "label": ("--dump", "--out", "--dry-run"),
        "dump": ("--evaluator", "--cpe-root", "--cfg", "--seed", "--lang-mode", "--dry-run"),
        "extract-head": ("--checkpoint", "--weights", "--out"),
    }
    for mode, flags in expect.items():
        proc = subprocess.run([sys.executable, str(SCRIPT), mode, "--help"], cwd=REPO,
                              capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, (mode, proc.stderr)
        for f in flags:
            if f == "--neg-rejected":
                continue  # fit help text mentions the flag in the mode blurb; builder test pins it
            assert f in proc.stdout, (mode, f)


# ------------------------------------------------------- adapter reuse / mirror

def test_adapter_imported_or_mirror_matches_known_values():
    ns = er._adapter_ns(er.find_next_dir())
    # split_of: deterministic, in-set, speaker-stable (formula pinned vs adapter when imported)
    for lang, spk in [("fr", "spk1"), ("fr", "spk2"), ("de", "spk1")]:
        v = ns.split_of(lang, spk)
        assert v in er.VALID_SPLITS
        assert v == ns.split_of(lang, spk)
    assert ns.item_id({"condition": "c", "filename": "f", "seed": 11}) == "c|f|11"
    assert ns.d1_label({"reject": None, "end_min": 1.0, "end_max": 1.1}) == \
        {"ok": True, "end_min": 1.0, "end_max": 1.1}
    assert ns.d1_label({"reject": "text_never_complete", "end_min": None, "end_max": None})["why"] == \
        "text_never_complete"
    meta = {"status": "COMPLETE", "effective_config": {"cfg": [2.0]},
            "checkpoint": {"sha256": "abc", "weights": "ema"}}
    assert ns.valid_for(meta, "ema") == {"checkpoint_sha256": "abc", "weights": "ema",
                                         "cfg": 2.0, "never_a_training_parent": True}
    with pytest.raises(ValueError):
        ns.valid_for(meta, "raw")
    if ns.source.startswith("imported"):
        for lang, spk in [("fr", "spk1"), ("it", "x"), ("hi", "y")]:
            assert ns.split_of(lang, spk) == er._mirror_split_of(lang, spk)


def test_mirror_join_agrees_with_adapter_on_clean_case():
    index = [
        {"condition": "c", "filename": "f1", "seed": 11, "language": "fr", "speaker": "s1", "ipa": "txt1"},
        {"condition": "c", "filename": "f2", "seed": 11, "language": "fr", "speaker": "s2", "ipa": "txt2"},
    ]
    items = [
        {"id": "c|f1|11", "split": "fit", "language": "fr", "end_min": 1.0, "end_max": 1.1, "reject": None},
        {"id": "c|f2|11", "split": "replay", "language": "fr", "end_min": 1.0, "end_max": 1.1, "reject": None},
    ]
    mpairs, mprob = er._mirror_join(index, items, verify_split=False)
    assert mprob == [] and [p[1]["id"] for p in mpairs] == ["c|f1|11", "c|f2|11"]
    ns = er._adapter_ns(er.find_next_dir())
    pairs, problems = ns.join(index, items, verify_split=False)
    assert problems == [] and [p[1]["id"] for p in pairs] == ["c|f1|11", "c|f2|11"]


# ------------------------------------------------------------ split filtering

def _spec(i, lang="fr", kind="good"):
    return {"filename": f"f{i}", "language": lang, "speaker": f"spk{i}",
            "ipa": f"ipa{i}", "kind": kind}


def test_crossing_text_filter_drops_all_splits():
    items = [
        {"id": "a", "split": "fit", "language": "fr", "ipa": "same text", "end_min": 1.0, "reject": None},
        {"id": "b", "split": "replay", "language": "fr", "ipa": "same text", "end_min": 1.0, "reject": None},
        {"id": "c", "split": "fit", "language": "fr", "ipa": "only fit", "end_min": 1.0, "reject": None},
        {"id": "d", "split": "fit", "language": "fr", "ipa": "only fit", "end_min": 1.0, "reject": None},
        {"id": "e", "split": "excluded", "language": "fr", "ipa": "whatever", "end_min": 1.0, "reject": None},
        {"id": "f", "split": "replay", "language": "fr", "ipa": None, "end_min": 1.0, "reject": None},
        {"id": "g", "split": "fit", "language": "fr", "ipa": "", "end_min": 1.0, "reject": None},
    ]
    kept, report = er.filter_items_crossing([], items)
    assert [k["id"] for k in kept] == ["c", "d", "f", "g"]  # same-split repeats and null/'' texts kept
    assert report["crossing_texts"] == ["same text"]
    assert sorted(report["dropped_crossing_ids"]) == ["a", "b"]  # BOTH occurrences dropped
    assert report["dropped_invalid_split_ids"] == ["e"]
    assert report["dropped_invalid_split"] == {"excluded": 1}
    assert report["n_before"] == 7 and report["n_after"] == 4


def test_crossing_filter_uses_dump_index_ipa_over_item_text():
    index = [{"condition": "c", "filename": "f1", "seed": 11, "language": "fr",
              "speaker": "s1", "ipa": "dump text"}]
    items = [{"id": "c|f1|11", "split": "fit", "language": "fr", "text": "item text",
              "end_min": 1.0, "reject": None},
             {"id": "c|f2|11", "split": "replay", "language": "fr", "text": "dump text",
              "end_min": 1.0, "reject": None}]
    kept, report = er.filter_items_crossing(index, items)
    assert report["crossing_texts"] == ["dump text"] and kept == []


def test_filter_pairs_crossing():
    pairs = [({"ipa": "x"}, {"id": "1", "split": "fit"}),
             ({"ipa": "x"}, {"id": "2", "split": "confirm"}),
             ({"ipa": "y"}, {"id": "3", "split": "replay"})]
    kept, report = er.filter_pairs_crossing(pairs)
    assert [p[1]["id"] for p in kept] == ["3"]
    assert report["crossing_texts"] == ["x"]


def test_labelled_share_and_counts():
    items = [
        {"id": "1", "split": "fit", "language": "fr", "end_min": 1.0, "reject": None},
        {"id": "2", "split": "fit", "language": "fr", "end_min": None, "reject": "text_never_complete"},
        {"id": "3", "split": "replay", "language": "de", "end_min": 2.0, "reject": None},
    ]
    assert er.labelled_share_by_language(items) == {
        "fr": {"n": 2, "labelled": 1, "labelled_share": 0.5},
        "de": {"n": 1, "labelled": 1, "labelled_share": 1.0}}
    counts = er.counts_by_split_language(items)
    assert counts["fit"]["fr"] == {"n": 2, "labelled": 1}
    assert counts["replay"]["de"] == {"n": 1, "labelled": 1}


# ------------------------------------------------------------ presented arrays

def test_presented_arrays_and_cfg1_identity():
    rng = np.random.default_rng(7)
    z = rng.normal(size=(30, 8)).astype("float32")
    arr = er.presented_arrays(z, 2.0)
    assert set(arr) == {"zc", "zu", "cfg"}
    assert np.array_equal(arr["zc"], z) and np.array_equal(arr["zu"], z)
    assert float(arr["cfg"]) == 2.0
    # features()=zu+1*(zc-zu) == zc at fit cfg 1, for ANY zu (zu=zc is inert)
    zu_other = rng.normal(size=(30, 8))
    assert np.allclose(er.cfg_features(z, z, 1.0), z, atol=1e-6)
    assert np.allclose(er.cfg_features(z, zu_other, 1.0), z, atol=1e-6)
    # ...and NOT the identity at cfg 2 with a different zu (the serving combination)
    assert not np.allclose(er.cfg_features(z, zu_other, 2.0), z, atol=1e-3)
    with pytest.raises(ValueError):
        er.presented_arrays(np.zeros((5,)), 2.0)


def test_prove_max_abs():
    w = np.array([1.0, 2.0])
    z = np.array([[1.0, 1.0], [0.0, 1.0]])
    dumped = z.dot(w) + 0.5
    assert er.prove_max_abs(w, 0.5, z, dumped) == pytest.approx(0.0)
    assert er.prove_max_abs(w, 0.5, z, dumped + 0.001) == pytest.approx(0.001)
    assert er.prove_max_abs(w, 0.5, z, dumped[:1]) is None          # length mismatch
    assert er.prove_max_abs(w, 0.5, z, [np.nan, 0.0]) is None       # non-finite never proves
    assert er.prove_max_abs(w, 0.5, np.zeros((2, 3)), dumped) is None  # wrong width


# ------------------------------------------------------------------ gates: diagnose

def test_evaluate_diagnose_healthy_and_pathology():
    healthy = er.evaluate_diagnose({
        "A": {"all": _row(100, never=1, early=2, late=10, good=87)},
        "B": {"all": _row(50, never=0, early=1, late=0, good=49)}})
    assert healthy["verdict"] == "EOS_HEALTHY" and healthy["recommendation"] == "SKIP-REPAIR"
    assert healthy["regimes"]["A"]["caps_equivalent_rate"] == 0.11  # reported, not gated
    assert healthy["regimes"]["A"]["premature_rate"] == 0.02

    never_fail = er.evaluate_diagnose({"A": {"all": _row(100, never=2, early=0, good=98)}})
    assert never_fail["verdict"] == "EOS_PATHOLOGY" and not never_fail["healthy"]

    early_fail = er.evaluate_diagnose({"A": {"all": _row(100, never=0, early=3, good=97)}})
    assert early_fail["verdict"] == "EOS_PATHOLOGY"


def test_evaluate_diagnose_premature_includes_empty():
    # empty (frame-0 stop) is disjoint from early in eos_replay.classify and
    # must count as premature: 3 empties / 100 fails the 2% diagnose gate
    # even with zero early.
    out = er.evaluate_diagnose({"A": {"all": _row(100, never=0, early=0, empty=3, good=97)}})
    assert out["verdict"] == "EOS_PATHOLOGY"
    assert out["regimes"]["A"]["premature_rate"] == 0.03
    assert out["regimes"]["A"]["premature_count"] == 3


def test_evaluate_diagnose_inconclusive_and_per_language_not_gated():
    unjudged = er.evaluate_diagnose({"A": {"all": _row(100, good=100)}, "B": {"all": _row(0)}})
    assert unjudged["verdict"] == "EOS_INCONCLUSIVE"
    assert er.evaluate_diagnose({})["verdict"] == "EOS_INCONCLUSIVE"
    # a small language with a bad early rate does not gate the regime verdict
    # (documented scope: regime-level judged rates; per-language rows reported)
    lang_bad = er.evaluate_diagnose({"A": {
        "all": _row(100, never=0, early=1, good=99),
        "by_language": {"xx": _row(2, early=2)}}})
    assert lang_bad["verdict"] == "EOS_HEALTHY"


# ------------------------------------------------------------------ stats: CP / McNemar

def test_cp_bounds_at_neon_anchor_sizes():
    # Neon #6a Q2 anchor values (one-sided 95% Clopper-Pearson)
    assert er.cp_upper(0, 20) == pytest.approx(0.1391, abs=0.001)   # 0/20 still allows 13.9%
    assert er.cp_upper(2, 55) == pytest.approx(0.110, abs=0.004)    # fit2 pooled unique
    assert er.cp_lower(1, 29) == pytest.approx(0.0018, abs=0.0008)  # <= 2%: catastrophe guard passes
    assert er.cp_lower(3, 29) == pytest.approx(0.029, abs=0.004)    # > 2%: catastrophe guard fails
    assert er.cp_upper(0, 80) == pytest.approx(0.0368, abs=0.001)   # covered pooled size
    assert er.cp_lower(0, 29) == 0.0
    assert er.cp_upper(5, 5) == 1.0
    assert er.cp_upper(0, 0) is None and er.cp_lower(0, 0) is None


def test_mcnemar_exact():
    assert er.mcnemar_p_more(0, 0) == 1.0
    assert er.mcnemar_p_more(1, 0) == pytest.approx(0.5)
    assert er.mcnemar_p_more(3, 0) == pytest.approx(0.125)
    assert er.mcnemar_p_more(6, 0) == pytest.approx(0.015625)
    assert er.mcnemar_p_more(0, 5) == 1.0
    # harm direction: 6 new premature vs 0 fixed is significant harm (p<0.05)
    assert er.mcnemar_p_more(6, 0) < 0.05


def test_dedupe_and_percentile():
    items = [{"filename": "a"}, {"filename": "b"}, {"filename": "a"}, {"filename": None}, {"filename": None}]
    kept, dropped = er.dedupe_by_filename(items)
    assert [k["filename"] for k in kept] == ["a", "b", None, None] and dropped == 1
    assert er.percentile([1, 2, 3, 4, 5], 50) == 3.0
    assert er.duration_range_s([1, 2, 3, 4, 5]) == [1.2, 4.8]
    assert er.duration_range_s([]) is None


# ------------------------------------------------------------------ gates: validate (Q2)

def _vitems(n, served, refit, bias=None, start=0):
    def pick(v, i):
        return v(i) if callable(v) else v
    return [{"filename": f"f{start+i}", "language": "fr", "duration_s": 2.0,
             "served": pick(served, i), "refit": pick(refit, i),
             "bias": pick(bias, i) if bias is not None else None}
            for i in range(n)]


def _vregime(items, pathological=True, share=1.0, screen_judged=None):
    screen = {"candidates": {"refit": {"replay": {"all": {"judged": len(items) if screen_judged is None else screen_judged}}},
                             "served": {"replay": {"all": {"judged": len(items)}}}}}
    return {"screen": screen, "pathological": pathological,
            "pathological_basis": "test", "labelled_share": share, "items": items}


def test_evaluate_validate_pass():
    items = _vitems(90, "late", "good")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["verdict"] == "PASS" and out["pass"]
    assert out["pooled"]["n_unique_judged"] == 90
    assert out["regimes"]["R"]["checks"]["premature_paired_nonregression"] is True


def test_evaluate_validate_inconclusive_underpowered_not_fail():
    # fit2-shaped: n=29, 1 premature of 29 — catastrophe bound passes
    # (CP-lower 0.18% <= 2%) but coverage floors (30/regime, 80 pooled) unmet
    items = _vitems(29, "late", lambda i: "early" if i == 0 else "good")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["verdict"] == "INCONCLUSIVE" and not out["pass"]
    assert out["regimes"]["R"]["status"] == "INCONCLUSIVE"
    assert out["regimes"]["R"]["checks"]["premature_cp_lower_le_0.02"] is True


def test_evaluate_validate_fail_modes():
    # catastrophe: 4 premature / 40 -> CP lower > 2%
    items = _vitems(40, "late", lambda i: "early" if i < 4 else "good")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["verdict"] == "FAIL"
    assert any("CP lower" in r for r in out["regimes"]["R"]["hard_fail_reasons"])

    # never: refit never-rate above 1% (and worse than served)
    items = _vitems(40, "late", lambda i: "never" if i < 2 else "good")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["verdict"] == "FAIL"
    assert any("never" in r for r in out["regimes"]["R"]["hard_fail_reasons"])

    # healthy guardrail regime must not regress on good-rate
    items = _vitems(90, "good", lambda i: "good" if i < 80 else "late", bias=None)
    out = er.evaluate_validate({"R": _vregime(items, pathological=False)})
    assert out["verdict"] == "FAIL"  # delta_good = -0.111 < -0.02 (also: no pathological regime)

    # pathological regime without the required +0.10 gain
    items = _vitems(90, "late", lambda i: "good" if i < 5 else "late")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["verdict"] == "FAIL"


def test_evaluate_validate_no_pathological_regime_is_inconclusive():
    items = _vitems(90, "good", "good")
    out = er.evaluate_validate({"R": _vregime(items, pathological=False)})
    assert out["verdict"] == "INCONCLUSIVE"
    assert any("no pathological" in r for r in out["pooled"]["inconclusive_reasons"])


def test_evaluate_validate_bias_only_use_bias_only_verdict():
    items = _vitems(90, "late", "good", bias="good")  # bias shift equally perfect
    out = er.evaluate_validate({"R": _vregime(items)}, pooled_bias_items=items, pooled_bias_shift=1.0)
    assert out["bias_only"]["passes_safety_gates"] is True
    assert out["bias_only"]["delta_good_refit_minus_bias"] == 0.0
    assert out["verdict"] == "USE_BIAS_ONLY" and not out["pass"]

    # refit clearly better than a passing bias-only -> PASS stands
    items2 = _vitems(90, "late", "good", bias=lambda i: "good" if i < 80 else "never")
    out2 = er.evaluate_validate({"R": _vregime(items2)}, pooled_bias_items=items2, pooled_bias_shift=1.0)
    assert out2["verdict"] == "PASS"

    # unsafe bias-only (premature-heavy) is reported but never compared
    items3 = _vitems(90, "late", "good", bias=lambda i: "early" if i < 30 else "good")
    out3 = er.evaluate_validate({"R": _vregime(items3)}, pooled_bias_items=items3, pooled_bias_shift=2.0)
    assert out3["bias_only"]["passes_safety_gates"] is False
    assert out3["verdict"] == "PASS"


def test_evaluate_validate_allow_unjudged_skips_regime():
    big = _vitems(90, "late", "good")
    small = _vitems(5, "late", "good", start=500)
    out = er.evaluate_validate(
        {"BIG": _vregime(big), "SMALL": _vregime(small)}, allow_unjudged_regime=True)
    assert out["regimes"]["SMALL"]["status"] == "SKIPPED_ALLOW_UNJUDGED"
    assert out["verdict"] == "PASS"  # pooled floors met by BIG alone
    out2 = er.evaluate_validate({"SMALL": _vregime(small)}, allow_unjudged_regime=True)
    assert out2["verdict"] == "INCONCLUSIVE"  # all skipped: no evidence


def test_evaluate_validate_dedupes_repeat_seeds_in_pooled():
    a = _vitems(50, "late", "good", start=0)
    b = _vitems(50, "late", "good", start=0)  # same filenames, "second seed"
    out = er.evaluate_validate({"S11": _vregime(a), "S29": _vregime(b)})
    # per-regime coverage met (50>=30) but pooled unique is 50 < 80
    assert out["pooled"]["n_unique_judged"] == 50
    assert out["pooled"]["n_deduped_repeat_seeds"] == 50
    assert out["verdict"] == "INCONCLUSIVE"


# ------------------------------------------------------------- command builders

def test_command_builders():
    lab = er.build_label_command("lab.py", ["d1", "d2,d3"], "items.jsonl")
    assert lab[1:] == ["lab.py", "d1,d2,d3", "items.jsonl", "--method", "ctc_prefix",
                       "--max-phone-error", "0.3"]
    with pytest.raises(ValueError):
        er.build_label_command("lab.py", [], "items.jsonl")

    fit = er.build_fit_command("fit.py", "pdump", "labels.json", "head.pt", "out.pt", l2="1e-3")
    assert fit[1:4] == ["fit.py", "fit", "--fit"]
    assert "pdump:labels.json" in fit and "--neg-rejected" in fit
    assert fit[fit.index("--cfg") + 1] == "1.0" or fit[fit.index("--cfg") + 1] == "1"
    assert fit[fit.index("--l2") + 1] == "1e-3"

    dump = er.build_dump_command("dump.py", "eval.py", "ck.pt", "panel.jsonl", "outd",
                                 cfg=2, seed=11, lang_mode="true", cpe_root="cpe",
                                 weights="ema", pocket_root="pk", phoneme_root="ph")
    assert dump[1] == "dump.py" and dump[2] == "eval.py"
    assert dump[dump.index("--eos-threshold") + 1] == "1000000000"
    assert dump.count("--cfg") == 1 and dump.count("--seed") == 1 and dump.count("--lang-mode") == 1
    with pytest.raises(ValueError):
        er.build_dump_command("dump.py", "e", "c", "p", "o", cfg=[1, 2], seed=11,
                              lang_mode="true", cpe_root="cpe", pocket_root="pk", phoneme_root="ph")
    with pytest.raises(ValueError):
        er.build_dump_command("dump.py", "e", "c", "p", "o", cfg=2, seed=11,
                              lang_mode="true", cpe_root=None, pocket_root="pk", phoneme_root="ph")


def test_dump_dry_run_cli():
    proc = _run_cli(["dump", "--dry-run", "--evaluator", "eval.py", "--checkpoint", "ck.pt",
                     "--panel", "panel.jsonl", "--out", "/nonexistent/outd", "--cfg", "2",
                     "--seed", "11", "--lang-mode", "true", "--cpe-root", "cpe",
                     "--weights", "ema", "--pocket-root", "pk", "--phoneme-root", "ph"])
    assert proc.returncode == 0, proc.stderr
    cmd = json.loads(proc.stdout)["command"]
    assert "1000000000" in cmd and cmd.count("--cfg") == 3 - 2  # exactly one --cfg token


def test_parse_regime_args():
    specs = er.parse_regime_args(["a/b/s11r", "x,y/z"], ["fr=p/fr11"])
    assert specs == [("s11r", "a/b/s11r"), ("x", "x"), ("z", "y/z"), ("fr", "p/fr11")]
    with pytest.raises(ValueError):
        er.parse_regime_args([], ["noequals"])
    with pytest.raises(ValueError):
        er.parse_regime_args(["a/same", "b/same"], [])  # duplicate regime name 'same'


# --------------------------------------------------------------- receipts / refuse

def test_receipt_schema_and_refuse_overwrite(tmp_path):
    out = tmp_path / "r.json"
    sha = er.write_json_atomic(out, {"schema": er.SCHEMA_DIAGNOSE, "verdict": "EOS_HEALTHY"})
    assert er.sha256_streamed(out) == sha
    body = json.loads(out.read_text())
    assert body["schema"] == "upb-eos-repair-diagnose/1"
    with pytest.raises(FileExistsError):
        er.write_json_atomic(out, {"schema": "x"})
    assert json.loads(out.read_text())["verdict"] == "EOS_HEALTHY"  # untouched


def test_diagnose_cli_refuses_existing_out(tmp_path):
    out = tmp_path / "diag.json"
    out.write_text("{}", encoding="utf-8")
    proc = _run_cli(["diagnose", "--dump", str(tmp_path / "nope"), "--items", str(tmp_path / "nope.jsonl"),
                     "--out", str(out)])
    assert proc.returncode == 6, (proc.stdout, proc.stderr)
    assert out.read_text() == "{}"


# --------------------------------------------------------- end-to-end diagnose

def test_diagnose_healthy_cli(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 5 + [("good", "replay")] * 5)
    dump = _make_dump(tmp_path, "s11r", specs)
    items = _write_items(tmp_path, specs)
    head = _write_head(tmp_path / "head_orig.pt")
    out = tmp_path / "diagnose.json"
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(items),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["schema"] == er.SCHEMA_DIAGNOSE
    assert body["verdict"] == "EOS_HEALTHY" and body["recommendation"] == "SKIP-REPAIR"
    assert body["tool_sha256"] and body["items_sha256"]
    assert body["next_sources"]["eos_replay.py"]["sha256"]
    assert body["valid_for"]["weights"] == "ema" and body["valid_for"]["cfg"] == 2.0
    reg = body["regimes"]["s11r"]
    assert reg["prove_status"] == "PROVEN" and reg["prove_max_abs_diff"] <= er.PROVE_TOLERANCE
    assert reg["table"]["all"]["judged"] == 10 and reg["table"]["all"]["good"] == 10
    assert body["items_filter"]["n_after"] == 10
    assert body["pooled"]["unique_by_filename"]["n_items"] == 10


def test_diagnose_pathology_cli(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 4 + [("good", "replay")] * 4
                        + [("never", "fit"), ("never", "replay")])
    dump = _make_dump(tmp_path, "s11r", specs)
    items = _write_items(tmp_path, specs)
    head = _write_head(tmp_path / "head_orig.pt")
    out = tmp_path / "diagnose.json"
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(items),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["verdict"] == "EOS_PATHOLOGY"
    assert body["gates"]["regimes"]["s11r"]["never_rate"] == 0.2
    assert body["regimes"]["s11r"]["table"]["by_language"]["fr"]["never"] == 2


def test_diagnose_excludes_confirm_split(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 5 + [("good", "replay")] * 5
                        + [("never", "confirm")] * 4)
    dump = _make_dump(tmp_path, "s11r", specs)
    items = _write_items(tmp_path, specs)
    head = _write_head(tmp_path / "head_orig.pt")
    out = tmp_path / "diagnose.json"
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(items),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)  # confirm nevers never read offline
    body = json.loads(out.read_text())
    assert body["verdict"] == "EOS_HEALTHY"
    assert body["regimes"]["s11r"]["n_confirm_excluded"] == 4
    assert body["regimes"]["s11r"]["table"]["all"]["judged"] == 10


def test_diagnose_duplicate_item_ids_fail_closed(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 3 + [("good", "replay")] * 3)
    dump = _make_dump(tmp_path, "s11r", specs)
    items_p = _write_items(tmp_path, specs)
    lines = items_p.read_text().splitlines()
    lines.append(lines[0])  # duplicate id
    items_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "diagnose.json"
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(items_p),
                     "--head", str(_write_head(tmp_path / "head_orig.pt")), "--out", str(out)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    assert not out.exists()


def test_diagnose_pooled_dedupes_repeat_seeds(tmp_path):
    pytest.importorskip("torch")
    plan = [("good", "fit")] * 3 + [("good", "replay")] * 3
    specs11 = _specs_plan(plan)
    dumps, all_specs = [], []
    for seed, name in ((11, "s11r"), (29, "s29r")):
        sp = [dict(s, seed=seed) for s in specs11]  # same filenames/speakers, other seed
        dumps.append(_make_dump(tmp_path, name, sp))
        all_specs += sp
    items_p = tmp_path / "items.jsonl"
    items_p.write_text("".join(json.dumps(r) + "\n" for r in _items(all_specs)), encoding="utf-8")
    head = _write_head(tmp_path / "head_orig.pt")
    out = tmp_path / "diagnose.json"
    args = ["diagnose"]
    for d in dumps:
        args += ["--dump", str(d)]
    args += ["--items", str(items_p), "--head", str(head), "--out", str(out)]
    proc = _run_cli(args)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["pooled"]["raw"]["n_items"] == 12
    assert body["pooled"]["unique_by_filename"]["n_items"] == 6
    assert body["pooled"]["unique_by_filename"]["n_deduped_repeat_seeds"] == 6


def test_diagnose_wrong_head_is_integrity_failure(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 2 + [("good", "replay")] * 2)
    dump = _make_dump(tmp_path, "s11r", specs)
    items = _write_items(tmp_path, specs)
    head = _write_head(tmp_path / "head_orig.pt", weight=(2.0, 0.0, 0.0, 0.0))  # wrong head
    out = tmp_path / "diagnose.json"
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(items),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    assert json.loads(out.read_text())["verdict"] == "INTEGRITY_FAILED"


def test_pipeline_healthy_skips_repair(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 5 + [("good", "replay")] * 5)
    dump = _make_dump(tmp_path, "s11r", specs)
    items = _write_items(tmp_path, specs)
    head = _write_head(tmp_path / "head_orig.pt")
    work = tmp_path / "pipe"
    proc = _run_cli(["pipeline", "--dump", str(dump), "--items", str(items), "--head", str(head),
                     "--out-dir", str(work)])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    body = json.loads((work / "pipeline_receipt.json").read_text())
    assert body["diagnose_verdict"] == "EOS_HEALTHY"
    assert body["stages"]["fit"]["status"] == "SKIPPED_HEALTHY"
    assert not (work / "fit").exists() and not (work / "export").exists()


def test_pipeline_explicit_missing_items_exit2(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 2 + [("good", "replay")] * 2)
    dump = _make_dump(tmp_path, "s11r", specs)
    head = _write_head(tmp_path / "head_orig.pt")
    work = tmp_path / "pipe"
    proc = _run_cli(["pipeline", "--dump", str(dump), "--items", str(tmp_path / "nope.jsonl"),
                     "--head", str(head), "--out-dir", str(work)])
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert not work.exists()  # no silent label launch, no work dir created


def test_pipeline_weights_headset_mismatch_upfront(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 2 + [("good", "replay")] * 2)
    dump = _make_dump(tmp_path, "s11r", specs)
    items = _write_items(tmp_path, specs)
    head = _write_head(tmp_path / "head_orig.pt")
    work = tmp_path / "pipe"
    proc = _run_cli(["pipeline", "--dump", str(dump), "--items", str(items), "--head", str(head),
                     "--weights", "ema", "--head-set", "raw", "--out-dir", str(work)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    assert not (work / "fit").exists()  # refused before fit


# --------------------------------------------------------- end-to-end validate

def _validate_fixture(tmp_path, n_fit, n_replay):
    specs = _specs_plan([("late", "fit")] * n_fit + [("late", "replay")] * n_replay)
    dump = _make_dump(tmp_path, "s11r", specs)
    items_p = tmp_path / "items.jsonl"
    items_p.write_text("".join(json.dumps(r) + "\n" for r in _items(specs)), encoding="utf-8")
    head_orig = _write_head(tmp_path / "head_orig.pt")
    head_refit = _write_head(tmp_path / "head_refit.pt", bias=1.0)  # fires frame 13: good
    return dump, items_p, head_orig, head_refit


def test_validate_pass_cli(tmp_path):
    pytest.importorskip("torch")
    dump, items_p, head_orig, head_refit = _validate_fixture(tmp_path, 30, 85)
    out = tmp_path / "validate.json"
    proc = _run_cli(["validate", "--dump", str(dump), "--items", str(items_p),
                     "--head-refit", str(head_refit), "--head-orig", str(head_orig),
                     "--regime-pathological", "s11r", "--out", str(out)])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["verdict"] == "PASS" and body["pass"]
    assert body["prove_status"] == "PROVEN"
    assert body["gates"]["pooled"]["n_unique_judged"] == 85
    assert body["coverage"]["languages"]["fr"]["judged_replay_unique"] == 85
    assert body["coverage"]["validated_duration_range_s"] is not None
    cand = body["regimes"]["s11r"]["screen"]["candidates"]
    assert cand["refit"]["replay"]["all"]["good"] == 85
    assert cand["served"]["replay"]["all"]["late"] == 85


def test_validate_use_bias_only_cli(tmp_path):
    # pooled fit judged >= 100 lets the pooled bias selection qualify (+1.0,
    # equally perfect here); refit does not beat it by +0.02 pooled Δgood.
    pytest.importorskip("torch")
    dump, items_p, head_orig, head_refit = _validate_fixture(tmp_path, 110, 85)
    out = tmp_path / "validate.json"
    proc = _run_cli(["validate", "--dump", str(dump), "--items", str(items_p),
                     "--head-refit", str(head_refit), "--head-orig", str(head_orig),
                     "--regime-pathological", "s11r", "--out", str(out)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["verdict"] == "USE_BIAS_ONLY" and not body["pass"]
    assert body["pooled_bias_shift"] is not None
    assert body["gates"]["bias_only"]["passes_safety_gates"] is True


def test_validate_without_head_orig_cannot_pass(tmp_path):
    pytest.importorskip("torch")
    dump, items_p, _head_orig, head_refit = _validate_fixture(tmp_path, 30, 85)
    out = tmp_path / "validate.json"
    proc = _run_cli(["validate", "--dump", str(dump), "--items", str(items_p),
                     "--head-refit", str(head_refit),
                     "--regime-pathological", "s11r", "--out", str(out)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["verdict"] == "INCONCLUSIVE" and body["prove_status"] == "not_proven_no_head"


# -------------------------------------------------------------------- fit smoke

def test_fit_cli_presents_proves_and_fits(tmp_path):
    pytest.importorskip("torch")
    # assign speakers by split_of until we have 12 fit + 12 replay labelled items
    specs, counts = [], {"fit": 0, "replay": 0}
    i = 0
    while counts["fit"] < 12 or counts["replay"] < 12:
        spk = f"spk{i}"
        split = er._mirror_split_of("fr", spk)
        if split in counts and counts[split] < 12:
            s = {"filename": f"f{i}", "language": "fr", "speaker": spk,
                 "ipa": f"texte {i}", "kind": "late", "split": split}
            specs.append(s)
            counts[split] += 1
        i += 1
        assert i < 500
    dump = _make_dump(tmp_path, "s11r", specs)
    items_p = tmp_path / "items.jsonl"
    items_p.write_text("".join(json.dumps(r) + "\n" for r in _items(specs)), encoding="utf-8")
    head = _write_head(tmp_path / "head_orig.pt")
    out_dir = tmp_path / "fitout"
    proc = _run_cli(["fit", "--dump", str(dump), "--items", str(items_p), "--head", str(head),
                     "--out-dir", str(out_dir), "--head-set", "ema"])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    body = json.loads((out_dir / "fit_receipt.json").read_text())
    assert body["schema"] == er.SCHEMA_FIT and body["status"] == "COMPLETE"
    assert body["fit_items_presented"] == 12 and body["l2"] == er.DEFAULT_L2
    assert body["neg_rejected"] is True
    assert body["prove_dumped_max_abs_diff"] <= er.PROVE_TOLERANCE
    assert body["prove_presented_max_abs_diff"] <= er.PROVE_TOLERANCE
    assert body["valid_for"]["weights"] == "ema" and body["valid_for"]["cfg"] == 2.0
    assert body["valid_for"]["threshold"] == -1.0 and body["valid_for"]["countdown"] == 1
    assert body["valid_for"]["lang_mode"] is None and body["valid_for"]["lang_mode_reason"]
    assert len(body["dumps"]) == 1 and len(body["dumps"][0]["index_sha256"]) == 64 \
        and len(body["dumps"][0]["meta_sha256"]) == 64
    assert body["next_sources"]["eos_replay.py"]["sha256"] \
        and body["next_sources"]["eos_fit_adapter.py"]["sha256"]
    assert body["fit_presented_by_language"] == {"fr": 12}
    assert (out_dir / "head_refit.pt").exists()
    presented = sorted((out_dir / "d1" / "dump" / "fr").glob("*.npz"))
    assert len(presented) == 12
    with np.load(presented[0]) as f:
        assert set(f.files) == {"zc", "zu", "cfg"}
    labels = json.loads((out_dir / "d1" / "labels_fit.json").read_text())["items"]
    assert len(labels) == 12 and all(v["ok"] for v in labels.values())  # no invented positives needed here


def test_fit_cli_drops_crossing_text_rows_and_items(tmp_path):
    """Regression (worker smoke 2026-12-17): a crossing text's ITEMS are dropped
    by the filter, so their dump rows must be dropped too or the strict join
    refuses on orphaned trajectories."""
    pytest.importorskip("torch")
    specs, counts = [], {"fit": 0, "replay": 0}
    i = 0
    while counts["fit"] < 6 or counts["replay"] < 6:
        spk = f"spk{i}"
        split = er._mirror_split_of("fr", spk)
        if split in counts and counts[split] < 6:
            specs.append({"filename": f"f{i}", "language": "fr", "speaker": spk,
                          "ipa": f"texte {i}", "kind": "late", "split": split})
            counts[split] += 1
        i += 1
        assert i < 500
    # one crossing text: same IPA in a fit speaker and a replay speaker
    for want in ("fit", "replay"):
        j = 1000
        while er._mirror_split_of("fr", f"x{j}") != want:
            j += 1
        specs.append({"filename": f"x{j}", "language": "fr", "speaker": f"x{j}",
                      "ipa": "même texte", "kind": "late", "split": want})
    dump = _make_dump(tmp_path, "s11r", specs)
    items_p = tmp_path / "items.jsonl"
    items_p.write_text("".join(json.dumps(r) + "\n" for r in _items(specs)), encoding="utf-8")
    head = _write_head(tmp_path / "head_orig.pt")
    out_dir = tmp_path / "fitout"
    proc = _run_cli(["fit", "--dump", str(dump), "--items", str(items_p), "--head", str(head),
                     "--out-dir", str(out_dir), "--head-set", "ema"])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    body = json.loads((out_dir / "fit_receipt.json").read_text())
    assert body["status"] == "COMPLETE"
    assert body["items_filter"]["crossing_texts"] == ["même texte"]
    assert len(body["items_filter"]["dropped_crossing_ids"]) == 2
    assert body["items_filter"]["n_index_rows_dropped_with_items"] == 2
    assert body["fit_items_presented"] == 6  # the crossing fit item was NOT presented


# ----------------------------------------------------------------------- export

def _export_receipts(tmp_path, head, source_sha, *, validate_pass=True, fit_head_sha=None,
                     val_head_sha=None, diagnose_verdict="EOS_PATHOLOGY", cfg=2.0):
    head_sha = er.sha256_streamed(head)
    fit_body = {
        "schema": er.SCHEMA_FIT, "status": "COMPLETE",
        "valid_for": {"checkpoint_sha256": source_sha, "weights": "ema", "cfg": cfg,
                      "threshold": -1.0, "countdown": 1, "lang_mode": "true",
                      "unknown_language": None,
                      "unknown_language_reason": "not recorded in dump meta effective_config"},
        "head_refit": {"sha256": fit_head_sha or head_sha},
        "fit_presented_by_language": {"fr": 10},
    }
    val_body = {
        "schema": er.SCHEMA_VALIDATE, "status": "PASS" if validate_pass else "FAIL",
        "pass": validate_pass, "verdict": "PASS" if validate_pass else "INCONCLUSIVE",
        "threshold": -1.0, "countdown": 1,
        "valid_for": {"checkpoint_sha256": source_sha, "weights": "ema", "cfg": cfg},
        "head_refit": {"sha256": val_head_sha if val_head_sha is not None else head_sha},
        "coverage": {"languages": {"fr": {"judged_replay_unique": 20, "n_replay_items": 22,
                                          "labelled_share": 0.9, "premature_count": 0,
                                          "premature_rate": 0.0, "never_count": 0, "never_rate": 0.0,
                                          "delta_good": 0.5, "delta_premature": 0.0}},
                     "validated_duration_range_s": [1.0, 5.0],
                     "duration_source": "test fixture"},
    }
    diag_body = {"schema": er.SCHEMA_DIAGNOSE, "verdict": diagnose_verdict}
    paths = {}
    for name, body in (("fit_receipt.json", fit_body), ("validate.json", val_body),
                       ("diagnose.json", diag_body)):
        p = tmp_path / name
        p.write_text(json.dumps(body), encoding="utf-8")
        paths[name] = p
    return paths["fit_receipt.json"], paths["validate.json"], paths["diagnose.json"]


def _export_fixture(tmp_path):
    torch = pytest.importorskip("torch")
    src = tmp_path / "train"
    src.mkdir(exist_ok=True)
    ck = {
        "model": {"flow_lm.out_eos.weight": torch.tensor([[1.0, 2.0]]),
                  "flow_lm.out_eos.bias": torch.tensor([0.5]),
                  "other": torch.tensor([[3.0]])},
        "ema": {"model.flow_lm.out_eos.weight": torch.tensor([[9.0, 9.0]]),
                "model.flow_lm.out_eos.bias": torch.tensor([0.9]),
                "model.other": torch.tensor([[4.0]])},
        "optimizer": {"state": torch.tensor([7.0])},
        "step": 500,
    }
    ckpt = src / "checkpoint_000500.pt"
    torch.save(ck, str(ckpt))
    (src / "config.json").write_text(json.dumps({"lr": 1}), encoding="utf-8")
    (src / "checkpoint_000500.json").write_text(json.dumps({"full": str(ckpt)}), encoding="utf-8")
    head = tmp_path / "head_refit.pt"
    torch.save({"weight": torch.tensor([[1.0, 3.0]]), "bias": torch.tensor([1.5])}, str(head))
    return src, ckpt, ck, head


def test_export_derives_checkpoint_and_proves(tmp_path):
    torch = pytest.importorskip("torch")
    src, ckpt, ck, head = _export_fixture(tmp_path)
    src_sha = er.sha256_streamed(ckpt)
    fit_p, val_p, diag_p = _export_receipts(tmp_path, head, src_sha)
    out_dir = tmp_path / "derived"

    receipt, code = er.run_export(source_dir=str(src), step=500, out_dir=str(out_dir),
                                  head_path=str(head), weights="ema",
                                  fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                                  diagnose_receipt_path=str(diag_p))
    assert code == 0 and receipt["status"] == "COMPLETE"
    derived = torch.load(str(out_dir / "checkpoint_000500.pt"), map_location="cpu", weights_only=False)
    assert derived["ema"]["model.flow_lm.out_eos.weight"].tolist() == [[1.0, 3.0]]  # replaced (ema set)
    assert derived["ema"]["model.flow_lm.out_eos.bias"].tolist() == [1.5]
    assert derived["model"]["flow_lm.out_eos.weight"].tolist() == [[1.0, 2.0]]      # raw set untouched
    assert torch.equal(derived["optimizer"]["state"], ck["optimizer"]["state"])     # optimizer carried
    assert torch.equal(derived["ema"]["model.other"], ck["ema"]["model.other"])
    assert er.sha256_streamed(ckpt) == src_sha                                      # source never overwritten
    vf = receipt["valid_for"]
    assert vf["checkpoint_sha256"] == src_sha and vf["weights"] == "ema" and vf["cfg"] == 2.0
    assert vf["threshold"] == -1.0 and vf["countdown"] == 1 and vf["lang_mode"] == "true"
    assert vf["unknown_language"] is None and vf["unknown_language_reason"]
    assert vf["covered_languages"] == ["fr"] and vf["unvalidated_languages"] == {}
    assert vf["held_out_languages_checked"] == [] and vf["scope"] == "CLOSED_LANGUAGE_SET_ONLY"
    assert vf["validated_duration_range_s"] == [1.0, 5.0]
    assert vf["export_stage"] == "CANDIDATE_PENDING_FREE_RUNNING_CONFIRM"
    assert vf["head_refit_sha256"] == er.sha256_streamed(head)
    assert vf["validate_binding"]["pass"] is True and vf["validate_binding"]["override_used"] is False
    assert receipt["lineage"]["parent"]["sha256"] == src_sha
    deriv = json.loads((out_dir / "derivation.json").read_text())
    assert deriv["status"] == "COMPLETE" and deriv["n_differences"] == 0
    assert deriv["head_written_as_given"] is True
    assert (out_dir / "config.json").exists()
    exp_receipt = json.loads((out_dir / "receipt.json").read_text())
    assert exp_receipt["schema"] == er.SCHEMA_EXPORT and exp_receipt["tool_sha256"]
    assert exp_receipt["next_sources"]["eos_replay.py"]["sha256"]

    with pytest.raises(FileExistsError):  # refuse overwrite
        er.run_export(source_dir=str(src), step=500, out_dir=str(out_dir),
                      head_path=str(head), weights="ema",
                      fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p))


def test_export_fail_closed_bindings(tmp_path):
    pytest.importorskip("torch")
    src, ckpt, _ck, head = _export_fixture(tmp_path)
    src_sha = er.sha256_streamed(ckpt)
    fit_p, val_p, diag_p = _export_receipts(tmp_path, head, src_sha)

    def call(out_name, **kw):
        args = dict(source_dir=str(src), step=500, out_dir=str(tmp_path / out_name),
                    head_path=str(head), weights="ema",
                    fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                    diagnose_receipt_path=str(diag_p))
        args.update(kw)
        return er.run_export(**args)

    # cfg must equal the fit receipt's valid_for.cfg
    with pytest.raises(ValueError, match="cfg"):
        call("d_cfg", cfg=1.5)
    assert not (tmp_path / "d_cfg").exists()
    # checkpoint sha expectation is enforced
    with pytest.raises(ValueError):
        call("d_sha", checkpoint_sha256="0" * 64)
    # missing receipts are refused outright
    with pytest.raises(ValueError, match="fit-receipt"):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "d_nofit"),
                      head_path=str(head), weights="ema", validate_receipt_path=str(val_p))
    with pytest.raises(ValueError, match="validate-receipt"):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "d_noval"),
                      head_path=str(head), weights="ema", fit_receipt_path=str(fit_p))

    # validate pass=False refused; explicit override stamps into valid_for
    _f2, val_fail_p, _d2 = _export_receipts(tmp_path / "sub", head, src_sha, validate_pass=False) \
        if (tmp_path / "sub").mkdir() or True else (None, None, None)
    with pytest.raises(ValueError, match="validate receipt pass"):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "d_fail"),
                      head_path=str(head), weights="ema",
                      fit_receipt_path=str(fit_p), validate_receipt_path=str(val_fail_p),
                      diagnose_receipt_path=str(diag_p))
    assert not (tmp_path / "d_fail").exists()
    receipt, code = er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "d_override"),
                                  head_path=str(head), weights="ema",
                                  fit_receipt_path=str(fit_p), validate_receipt_path=str(val_fail_p),
                                  diagnose_receipt_path=str(diag_p), override_validate_fail=True)
    assert code == 0 and receipt["valid_for"]["validate_override"]["validate_pass"] is False
    assert receipt["valid_for"]["validate_binding"]["override_used"] is True

    # head sha mismatch vs validate receipt refused
    _f3, val_bad_sha_p, _d3 = _export_receipts(tmp_path / "sub2", head, src_sha, val_head_sha="0" * 64) \
        if (tmp_path / "sub2").mkdir() or True else (None, None, None)
    with pytest.raises(ValueError, match="head sha256"):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "d_badsha"),
                      head_path=str(head), weights="ema",
                      fit_receipt_path=str(fit_p), validate_receipt_path=str(val_bad_sha_p))

    # supplied diagnose receipt must be EOS_PATHOLOGY (healthy = never export)
    _f4, _v4, diag_healthy_p = _export_receipts(tmp_path / "sub3", head, src_sha,
                                                diagnose_verdict="EOS_HEALTHY") \
        if (tmp_path / "sub3").mkdir() or True else (None, None, None)
    with pytest.raises(ValueError, match="EOS_PATHOLOGY"):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "d_healthy"),
                      head_path=str(head), weights="ema",
                      fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                      diagnose_receipt_path=str(diag_healthy_p))


def test_coverage_contract_pure():
    fit_body = {"fit_presented_by_language": {"fr": 10, "it": 5}}
    val_body = {"coverage": {"languages": {
        "fr": {"judged_replay_unique": 20, "labelled_share": 0.9, "premature_count": 0,
               "premature_rate": 0.0, "never_count": 0, "never_rate": 0.0,
               "delta_good": 0.4, "delta_premature": 0.0},
        "it": {"judged_replay_unique": 20, "labelled_share": 0.05, "premature_count": 0,
               "premature_rate": 0.0, "never_count": 0, "never_rate": 0.0,
               "delta_good": 0.1, "delta_premature": 0.0},
        "de": {"judged_replay_unique": 25, "labelled_share": 0.8, "premature_count": 0,
               "premature_rate": 0.0, "never_count": 0, "never_rate": 0.0,
               "delta_good": 0.0, "delta_premature": 0.01},
    }, "validated_duration_range_s": [0.5, 9.0]}}
    cov = er.coverage_contract(fit_body, val_body)
    assert cov["covered_languages"] == ["de", "fr"]
    assert cov["unvalidated_languages"] == {"it": "LOW_LABEL_COVERAGE"}
    assert cov["held_out_languages_checked"] == ["de"]  # in validate, absent from fit-presented
    assert cov["scope"] == "HELD_OUT_GUARDRAIL_PASSED"
    assert cov["export_stage"] == er.EXPORT_STAGE

===== FILE 2 tool report sec7: reviews/20261217_eosrepair_tool/REPORT.md =====
# `eos_repair.py` — gated D1 EOS repair tool: build + smoke report

**Date:** 2026-12-17 · **Status:** Experimental (pure core tested, worker CPU
smokes run; Neon review #6a received 2026-12-17 and its blocking fixes
applied in the fix pass of §7 below — **re-review still pending**, promotion
of any result from this tool waits for it per `docs/REVIEW_POLICY.md`).
**Corrections to the original text below (Neon #6a):** the original
"all outputs written atomically" claim was false for derivation/config/
index/labels/stems/extract writes (now fixed, §7.8); original `diagnose`
read the confirm split offline (now excluded, §7.2); `fit2`'s pooled
`n=83` screen double-counts repeat seeds s11r/s29r of one panel (honest
unique pooled replay n = 55–58, §7.4); `DEFAULT_SHIFTS` sign is now
verified in `eos_replay.stop_frame` (shift ADDED to logits) and the grid
extended to +4 (§7.4). §4's validate FAIL is superseded by §7.9.
**Ownership honoured:** only `experiments/prosody/eos_repair.py` (new),
`tests/test_eos_repair.py` (new), one appended section (§30) in
`docs/RESEARCH_TOOLS.md`, and this report. No GPU entries queued, no worker
trees modified (one staging copy on dgx, below).

## 1. What was built

`experiments/prosody/eos_repair.py` — the official post-training EOS repair
tool implementing the D1 mechanism (refit ONLY the linear EOS head on the
checkpoint's own free-running states) as a gated pipeline:
`diagnose → (skip if healthy) → label → fit → validate → export`.

| mode | contract (detail in the module docstring + RESEARCH_TOOLS §30) |
|---|---|
| `diagnose` | Offline replay of the original head per regime/language (`eos_replay.table`/`replay`); `EOS_HEALTHY` exit 0 / SKIP-REPAIR iff every regime judged never-rate ≤ 1% and early ≤ 2%; `EOS_PATHOLOGY` exit 3 otherwise; no-judged/head-proof failure exit 4 |
| `fit` | Present+prove+fit via the unchanged `tools/eos/eos_head_refit.py` subprocess (`--branch cfg --cfg 1 --l2 1e-3 --neg-rejected`); speaker-disjoint splits (`eos_fit_adapter.split_of`/`join`) plus text-disjoint drops; outputs `head_refit.pt` + `fit_receipt.json` |
| `validate` | `eos_replay.screen` refit vs served per regime on the replay split: judged ≥ 20, good-rate >, early ≤ 0.02, never == 0, beats bias-only when present; exit 0 PASS / 4 FAIL |
| `export` | Derived checkpoint via imported `derive_eos_ckpt` logic (one weight set, whole-checkpoint bit-exact proof incl. optimiser, `valid_for {checkpoint_sha256, weights, cfg}`); standalone dir + `receipt.json` lineage |
| `pipeline` | All of the above, label stage when items missing, head extracted from `--checkpoint` when `--head` absent; fail-closed, healthy ⇒ skip exit 0 |
| `label` / `dump` / `extract-head` | Command builders + subprocess wrappers (dump is optional; coordinator queues GPU dumps) |

Cross-cutting: refuse-overwrite everywhere (exit 6), atomic writes
(tmp+fsync+replace), streamed sha256 receipts, phase timings. Pure core
(filtering, gates, presented-array builder, command builders, receipt
assembly) imports numpy+stdlib only; torch is lazy inside head-load /
extract / export / fit-proof IO. Fit maths is **not** reimplemented — the
historical fit tool, `eos_replay`, `eos_fit_adapter` helpers and
`derive_eos_ckpt` are reused by import/subprocess (located via
`--eos-next-dir` / `$UPB_EOS_NEXT_DIR` / repo `experiments/r9/next`; small
pure mirrors of the adapter helpers are the fallback for a staged
single-file copy, pinned by tests against the real module).

## 2. Design decisions and deviations from `eos_fit_adapter.py`

1. **Presentation fix (required, 2026-12-17 staging discovery).** Repo
   `eos_fit_adapter.py` still writes presented npz with only `zc`, which
   the fit tool rejects (`_load` reads `zc`,`zu`,`cfg`). The dgx staging
   copy (`~/upb-runtime/staging-night3/eos/eos_fit_adapter.py`) patched it
   to `zc=zu=z, cfg=2.0` + `--neg-rejected` (sha256 `9ce9589f…` vs repo
   `54b8775a…`). This tool always presents `zc` AND `zu` AND `cfg`
   (`zu=zc=z`, `cfg` = serving cfg stored for provenance) and **proves it
   explicitly** twice: original head vs dumped logits for every joined
   pair, and original head on presented `zc` vs dumped logits for every
   presented item (both ≤ 2e-3, recorded). At fit `--cfg 1`,
   `features = zu + 1·(zc−zu) = zc` for any `zu`, so `zu=zc` is inert —
   tested directly (`cfg_features` identity, incl. with a random `zu`).
2. **`--neg-rejected` always passed.** Repo adapter does not pass it; the
   staged copy does. Labels are never converted to positives here. Honest
   limit, recorded in docs: the fit tool's `negative_bound` only fires for
   `why="ends_disagree"` + CER<0.5 labels, which the current labeller
   (`eos_label_dump.py`) does not emit — fit2/smoke both got
   `n_neg_only_items=0`. The flag is wired and recorded, not claimed
   effective.
3. **Text-disjoint filtering drops dump rows with items (bug found by smoke,
   then fixed).** First fit smoke on dgx refused: dropping crossing-text
   *items* left their trajectories in the index, failing the adapter's
   strict join ("dumped trajectories have no labelled item"). Fix: the
   dropped ids' index rows are dropped too (`n_index_rows_dropped_with_items`
   in the fit receipt) — the tool now does itself what the coordinator did
   manually with `*_filt` dump dirs / `items3.jsonl` exclusions. Regression
   test `test_fit_cli_drops_crossing_text_rows_and_items` pins it.
4. **Per-regime subset joins for diagnose/validate** (adapter `join` is
   strict-equality over one merged index). Diagnose/validate join each
   regime's rows to the kept items and count missing labels; fit keeps the
   adapter's strict join over the merged, row-filtered index (fail-closed
   on universe mismatches — demonstrated by the first smoke refusal:
   items_merged vs only s11r+fr dumps → exit 4, nothing written).
5. **Diagnose gate uses the never-rate** (≤1%), with late+never reported as
   caps-equivalent but not gated — per the task spec's "caps-proxy
   (never)". A late-but-always-stopping checkpoint reads HEALTHY; this is
   documented as a limit, not hidden. No-judged regimes give
   `EOS_INCONCLUSIVE` exit 4 (repo fail-closed convention), not pathology.
6. **Validate bias-only gate is vacuous when no shift qualifies.** If
   `eos_replay.screen`'s fit-split selection chooses no shift (e.g. fit2:
   `chosen=None`), there is no bias-only candidate to beat; the gate is
   recorded `NOT_APPLICABLE_NO_QUALIFYING_SHIFT` instead of failing the
   refit for the baseline's refusal. When a candidate exists, refit must
   beat its replay good-rate (else `BIAS_ONLY_AT_LEAST_AS_GOOD_AS_REFIT`
   is recorded). All-skipped regimes (allow-unjudged) never PASS.
7. **Export replicates `derive_eos_ckpt`'s publish/config/index steps with
   its imported `replace_head`/`tree_diff`** rather than shelling to its
   CLI, because export must additionally record `valid_for {sha,weights,cfg}`
   (checked against source sha and fit receipt), embed gate summaries, and
   write our `receipt.json`. The derivation proof itself is the imported
   code path, unchanged.

## 3. Tests (dev machine)

`python3 -m pytest -q tests/test_eos_repair.py` → **28 passed** (12.5 s):
import-without-torch; CLI help for all 8 subcommands; adapter
import/mirror agreement (split_of/item_id/d1_label/valid_for/join);
crossing-text + invalid-split filtering (both occurrences dropped,
dump-index IPA precedence, null/'' texts kept); labelled-share/counts;
presented-npz cfg-1 identity for arbitrary `zu` + proof math (incl.
non-finite ⇒ None); diagnose gates (healthy/pathology per regime,
inconclusive on unjudged, per-language rows reported-not-gated);
validate gates (pass, bias-beats-refit, good/early/never failures,
unjudged + allow-unjudged semantics); command builders (label/fit/dump,
single-valued cfg/seed/lang-mode, threshold 1e9); refuse-overwrite
(receipt + diagnose CLI exit 6); synthetic end-to-end diagnose
(healthy/pathology/wrong-head), pipeline healthy-skip, validate PASS,
fit (presented keys, proof maxima, receipt schema), fit crossing
regression, export (ema-only replacement, optimiser carried, source sha
unchanged, cfg/sha refusals). One bug was caught by these tests during
development (`eos_replay.table` with a language key has no `"all"` row —
diagnose now calls `table` twice exactly as `screen` does).

## 4. Worker CPU smokes (dgx, via `~/fable-upb-staging/cpu.sh`, staging copy only)

Staged copy: `~/upb-runtime/staging-eosrepair/eos_repair.py`
(final sha256 `652611d1…`, identical local/staged/receipt-recorded).
No deployed tree was modified; `--eos-next-dir ~/upb-runtime/staging-night3/eos`
(read-only) supplied `eos_replay`/`eos_fit_adapter`. Artifacts:
`~/upb-runtime/staging-eosrepair/{diagnose.json,validate.json,fit_smoke/,head_orig.pt,items_all.jsonl}`.

- **`extract-head`** on `B3DONOR25-11/train/checkpoint_000500.pt` ema →
  sha256 `3e6a7ff9…` (matches dump metas), head sha `08d62279…`.
- **`diagnose`** (s11r + s29r + fr11 dumps, union items 504 = `items.jsonl`
  + `items_fr.jsonl`): filter dropped the 2 crossing texts / 8 items
  (en×2, yo×2 across seeds — the same 8 the coordinator marked `excluded`
  in `items3.jsonl`). **Verdict `EOS_PATHOLOGY`, exit 3**:
  s11r judged 79, never 0.0886, early 0.038, caps-equivalent 0.7468;
  s29r judged 82, never 0.122, early 0.0122, caps-eq 0.7927;
  fr judged 88, never 0.0114, early 0.0455, caps-eq 0.4318.
  Head proof ≤ 2.8e-6 in all regimes. Per-language tables in the receipt
  (e.g. s11r cs late 13/15, yo never 1/2 judged, hi labelled 2/30).
- **`fit`** (same universe): first attempt refused correctly (exit 4,
  mismatched items/dumps — §2.4); after the row-drop fix,
  **COMPLETE exit 0, exactly reproducing the coordinator's `fit2`**:
  161 presented items, 82 labelled fit items, 19,181 frames / 12,686 pos,
  cosine-to-original 0.64468 (fit2: 0.64467), bias −0.2942 → 1.9313
  (fit2: 1.9306), `n_neg_only_items=0`, phase costs prove 0.9 s +
  present 0.9 s + fit 7.0 s + screen 0.2 s. Replay screen identical to
  fit2's: served good 33/83 (never 7) → refit good 76/83 (never 0,
  early 2/83). Labelled shares (kept): fr 0.88, it 0.89, cs 0.65, en 0.54,
  sw 0.57, rw 0.60, yo 0.16, hi 0.05, xh 0.05.
- **`validate`** of `fit2/head_refit.pt` per regime (s11r + fr11,
  `items_merged.jsonl`, head proof PROVEN): **FAIL, exit 4** —
  refit early-rate 1/29 (s11r) and 1/26 (fr) both > 0.02, while
  good-rate improves (0.24→0.90, 0.73→0.96), never == 0 both regimes,
  bias gate not-applicable (`chosen=None`). So under the pre-registered
  gates this particular refit must **not** be exported without a
  coordinator decision (e.g. wider per-regime panels, an `allow` recorded
  with reasons, or a different fit universe) — the tool's job is to say so
  fail-closed, which it does. (Denominators are smaller than fit2's pooled
  83 because validate here used s11r+fr only, per regime.)

## 5. Coordinator commands for a full pipeline run on a fresh checkpoint

Deploy first (symmetric, hash-verified per AGENTS rule 11): this script +
`tools/eos/eos_head_refit.py` + `experiments/r9/next/{eos_dump,eos_label_dump,eos_fit_adapter,eos_replay,derive_eos_ckpt}.py`
at the same sha256 on both workers; record fingerprints. Then, per regime
panel (GPU dump entries — one entry first, read its `eos_dump.json`):

```bash
# GPU dump (per seed/panel; --cfg/--seed/--lang-mode single-valued, head silenced)
python3 eos_repair.py dump --dry-run --evaluator <EVAL> --checkpoint <CKPT> \
  --panel <PANEL.jsonl> --out <DUMP_DIR> --cfg 2 --seed 11 --lang-mode true \
  --cpe-root <CPE> --weights ema --model-dir <M> --pocket-root <P> --phoneme-root <PH>
# (drop --dry-run to actually run it as the queued entry's command)
```

CPU stages (worker, `cpu.sh`, after dumps COMPLETE):

```bash
STAGE_OUT=~/upb-runtime/exp/nc1/EOSREPAIR-<ARM>
# one-shot (diagnose exit 3 = pathology = proceed; healthy exits 0 with SKIP-REPAIR):
~/fable-upb-staging/cpu.sh eos_repair.py pipeline \
  --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --checkpoint <CKPT> --weights ema --out-dir $STAGE_OUT
# staged equivalents (each exit code is the gate):
~/fable-upb-staging/cpu.sh eos_repair.py diagnose --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --items $STAGE_OUT/items.jsonl --head head_orig.pt --out $STAGE_OUT/diagnose.json   # 0 healthy / 3 pathology
~/fable-upb-staging/cpu.sh eos_repair.py fit --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --items $STAGE_OUT/items.jsonl --head head_orig.pt --out-dir $STAGE_OUT/fit --l2 1e-3
~/fable-upb-staging/cpu.sh eos_repair.py validate --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --items $STAGE_OUT/items.jsonl --head-refit $STAGE_OUT/fit/head_refit.pt \
  --head-orig head_orig.pt --out $STAGE_OUT/validate.json                              # 0 PASS only
~/fable-upb-staging/cpu.sh eos_repair.py export --checkpoint <CKPT> --out-dir $STAGE_OUT/export \
  --head-refit $STAGE_OUT/fit/head_refit.pt --weights ema --cfg 2 \
  --fit-receipt $STAGE_OUT/fit/fit_receipt.json --validate-receipt $STAGE_OUT/validate.json \
  --diagnose-receipt $STAGE_OUT/diagnose.json
```

Exported dirs are inference-only (`valid_for` recorded; evaluate with the
recorded `--weights`); free-running confirmation generations on the derived
checkpoint remain a separate coordinator-queued step before any release.

## 6. NOT verified

- Independent/Neon review of this tool (Experimental until then); the
  `pipeline` label stage and `dump` subprocess path were **not** executed
  on a worker (label needs the recogniser env + dumped wavs; dump is GPU) —
  only their command builders + `dump --dry-run` were tested.
- `export` on a real worker checkpoint (tested on synthetic checkpoints on
  the dev machine + via the imported derive proof; the dgx smokes stopped
  at validate FAIL, correctly).
- `fit`/`validate`/`diagnose` on dgx2 (only dgx staged); symmetric
  deployment hashes are the coordinator's step.
- Whether `--neg-rejected` can ever fire with the current labeller's reject
  vocabulary (smoke: 0 negative-only items — the hard-negative path is
  wired but effectively inert until labeller/tool vocabularies meet; needs
  a labeller-side decision, not a silent mapping invented here).
- Any scientific claim about a specific checkpoint: the smokes reproduce
  `fit2`'s screen and diagnose B3500's pathology; free-running behaviour of
  a refit head was not measured here.

## 7. Fix pass (Neon #6a, 2026-12-17) — fix-by-fix mapping

Authoritative source: `reviews/20261217_neon6/NEON_RAW6A_20261217.txt`
Q1–Q5. Tests: **45 passed** (`python3 -m pytest -q tests/test_eos_repair.py`).
Verified in `eos_replay.py` source before redesigning: `stop_frame` adds
the shift to every logit (`v + shift > threshold`, positive = earlier
stop), and `classify` assigns exactly one of empty/early/good/late/never
per judged item (empty checked before early), so `premature = early +
empty` is disjoint and well-defined.

| # | Neon item | Fix |
|---|---|---|
| 7.1 | Export fail-closed (Q1.1, Q5.1.1/1.2) | cfg must equal fit valid_for.cfg (mismatch refuses, tested); `--fit-receipt` + `--validate-receipt` required, validate `pass is True` required unless `--override-validate-fail` (stamped `valid_for.validate_override` + `validate_binding`); head sha256 must match BOTH receipts; supplied diagnose receipt must be EOS_PATHOLOGY (pipeline always supplies); head check vs INPUT head dict reshaped/cast, both tensors values+dtypes. Tests: `test_export_fail_closed_bindings` (9 refusal/override cases). |
| 7.2 | Diagnose reads confirm (Q1.2.1) | Diagnose evaluates fit+replay only (tables, proof loop, labelled shares); `n_confirm_excluded` recorded. Test pins healthy verdict with confirm nevers present. |
| 7.3 | `_prepare` hardening (Q1.2.2–4) | Enforces valid_for agreement across regime metas (missing meta = refusal), duplicate item/row ids raise (no silent overwrite; malformed rows propagate), merged-universe speaker/`split_of`/language agreement via the real `adapter.join(verify_split=True)`; only crossing/invalid drops explain missing labels — everything else fails closed. Validate PASS additionally requires `--head-orig` proof (missing ⇒ INCONCLUSIVE). Tests: duplicate-id diagnose CLI, confirm exclusion, wrong-head integrity. |
| 7.4 | Two-level paired gate (Q2, Q1.3–4) | New `evaluate_validate`: premature=early+empty; per-regime unique judged ≥30 + labelled_share ≥0.50 and pooled unique ≥80 (dedupe by filename, first wins) else INCONCLUSIVE; pooled premature ≤0.03 + CP-upper ≤0.08; per-regime premature ≤0.05 + CP-lower ≤0.02 + paired non-regression (net ≤ max(1,⌊0.02n⌋), exact McNemar p>0.05 via pure-python binomial tails); never ≤1% and ≤ served; pathological Δgood ≥+0.10 + McNemar gain p<0.05, healthy Δgood ≥−0.02, ≥1 pathological significant gain; ONE pooled bias shift on pooled fit split, grid extended to +4 (sign verified), compared only if bias-only passes pooled premature/never safety, refit must lead by Δgood ≥+0.02 else USE_BIAS_ONLY. Precedence FAIL > USE_BIAS_ONLY > INCONCLUSIVE > PASS. Denominator parity vs screen asserted. CP/McNemar pure functions tested at Neon anchors (CP-upper(2,55)=11.0%, CP-lower(1,29)=0.18%, CP-lower(3,29)=2.9%, CP-upper(0,20)=13.9%). |
| 7.5 | Coverage contract (Q3) | Export `valid_for` gains `covered_languages` (unique judged ≥15 + share ≥0.50 + catastrophe guard + never ≤1%), `unvalidated_languages` with reasons (LOW_LABEL_COVERAGE first), `held_out_languages_checked` (held-out-from-fit guardrail passers; else `scope=CLOSED_LANGUAGE_SET_ONLY`), `validated_duration_range_s=[p05,p95]` (item end_max, fallback frames/12.5), `export_stage=CANDIDATE_PENDING_FREE_RUNNING_CONFIRM`. Pure `coverage_contract` + test. |
| 7.6 | Receipt provenance (Q4) | fit_receipt records dump dirs + index/meta sha256; ALL receipts record eos_replay/eos_fit_adapter/derive sha256 (`next_sources`); valid_for gains threshold/countdown/lang_mode/unknown_language (explicit null+reason when metas don't record them — serving threshold is the production −1, never the dump's silenced 1e9). |
| 7.7 | Pipeline (Q1.5.5) | Explicit missing `--items` → FileNotFoundError, CLI exit 2, no work dir, no silent label launch (label stage only when `--items` not given). `--weights`/`--head-set` validated upfront against each other AND dump metas before any stage/fit. Tests pin both. |
| 7.8 | Atomic writes (Q1.5.4) | derivation/config/index/labels/stems/logs via tmp+fsync+replace (`write_json_atomic`/`write_text_atomic`); `extract_head_to` fsyncs before replace; torch checkpoint save fsynced before proof reload. |
| 7.9 | Diagnose denominators (Q1.3.1) | Pooled raw AND unique-by-filename counts in diagnose receipt (smoke: raw 316 fit+replay items → unique 188, 128 repeat-seed duplicates dropped). Repeat-seed non-independence noted in docs (fit2 pooled replay 83 judged = 55 unique s11r+fr items at first count; 58 with s29r-only-judged filenames unioned). |

### 7.9-fit2 recomputed under the Q2 gate (worker re-smoke, dgx)

Staged final script sha256 `3470929d…` (identical local/staged).
`diagnose2`: EOS_PATHOLOGY exit 3 (fit+replay only: s11r judged 55
never 9.1% premature 3.6%; s29r judged 56 never 14.3%; fr judged 54
never 1.9%). `validate3` (all three regimes, pathological per diagnose,
fit2 head, head proof PROVEN): **INCONCLUSIVE exit 4** — exactly Neon's
expected verdict. No hard gate fails: per-regime premature CP-lowers
0.18%/0.00%/0.20% ≤ 2%, paired premature non-regression passes
(net new 0/0/+1 within limit, McNemar harm p 1.0/1.0/0.5), never 0
everywhere, Δgood +0.655/+0.643/+0.231 with significant paired gains.
Coverage floors unmet: unique judged 29/28/26 < 30, labelled shares
0.468/0.452 < 0.50 (multi-lang regimes), pooled unique 58 < 80, pooled
premature 2/58 = 3.45% with CP-upper 10.5% > 8% recorded as
underpowered (not hard FAIL). No pooled bias shift qualified
(`chosen=None` over the extended grid), so the bias gate is
NOT_APPLICABLE. Coverage by language: only fr (26 unique, share 0.84)
and it (9) approach floors; hi/xh 0 judged (share 0.0), yo share 0.19 —
export would stamp them `LOW_LABEL_COVERAGE` unvalidated. fit2 remains
eligible for widened panels (≥30/regime, ≥80 pooled unique) or an
explicit coordinator override to free-running confirmation; it is not
auto-PASS and not FAIL.

### 7.10 Remaining NOT verified (after fix pass)

- Neon re-review of the fixed code (this pass implements #6a; a fresh
  review round is still required before results are authoritative).
- Worker execution of `export` on a real checkpoint and of the full
  `pipeline` (label stage + dump subprocess paths still unexecuted on a
  worker; builders/dry-run tested). dgx2 staging of the final script.
- `--neg-rejected` effectiveness (still 0 negative-only items with the
  current labeller vocabulary; unchanged from §6).
- CONDITION: pooled bias *selection* sees repeat-seed items repeatedly
  (upstream `choose_shift` semantics); the bias *comparison* is on the
  de-duplicated pooled set. Documented in §30.

===== FILE 3 RESEARCH_TOOLS sec30: docs/RESEARCH_TOOLS.md (sec30) =====
## 30. `eos_repair.py` — gated post-training EOS (D1) repair — Experimental

**Problem / scientific basis.** A checkpoint can run to the frame cap with
long trailing silence even though its backbone states still separate
"speaking" from "done": training moved the backbone, so the linear EOS
head (`flow_lm.out_eos`) is calibrated to states the model no longer
produces free-running. The historical **D1** repair refits ONLY that head
(item-balanced logistic regression, L2 towards the original head, bias set
on the fit split at early ≤ 2%) on the checkpoint's own head-silenced
free-running states and swaps the two tensors into a copy — no acoustic
weight changes (`reviews/20261217_eosrepair/REPORT.md` §§2–3, §7 mapping;
November R2h: caps AFR 15–20% → 0, wasted 2.5–3.5 s/item → 0.01–0.02 s).
December multi-regime screens (`reviews/20261217_night3/RECEIPT.md`;
EOSDUMP-B3500/DEACQ worker artifacts) showed the refit is regime-specific
and can harm a healthy checkpoint (DE control), so this tool is gated:
`diagnose → (skip if healthy) → label → fit → validate → export`,
fail-closed at the first failed gate. Gates are the Neon #6a Q2 two-level
paired design (below). **Experimental until independent review closes** —
pure core tested, worker CPU smokes run (§Example; `fit` smoke reproduces
coordinator `fit2`, `validate` of fit2 reads INCONCLUSIVE under the new
gate); no GPU path is run by this tool except via optional `dump`/`label`
subprocesses (coordinator-queued entries).

**How (reuse, no reimplemented fit maths).** Dumps:
`experiments/r9/next/eos_dump.py` (head silenced at threshold 1e9, states
via forward hook). Labels: `eos_label_dump.py` (`ctc_prefix` content ends;
rejected items stay in denominators). Fit: the unchanged historical
`tools/eos/eos_head_refit.py fit --branch cfg --cfg 1 --l2 1e-3
--neg-rejected` as a subprocess — bias selection inside that tool on the
fit split only. Replay/screen: `eos_replay.py` (`replay`/`table`/`screen`).
Splits: speaker-disjoint `eos_fit_adapter.split_of` (join-verified,
enforced in diagnose/validate by `_prepare` over the merged universe:
valid_for agreement across regime metas, duplicate-id failures, strict
adapter-join semantics) PLUS text-disjoint filtering (a text in >1 split
drops ALL its items and their dump rows, reported; any other missing
label fails closed). **Confirm split is never read offline** (diagnose
and validate evaluate fit+replay only; confirm is reserved for
free-running confirmation). Presentation follows `eos_fit_adapter.py`
with the 2026-12-17 staging fix: presented `.npz` carry `zc` AND `zu`
AND `cfg` with `zu = zc = z`; at fit `--cfg 1`, `features =
zu+1·(zc−zu) = zc` for any `zu`, so `zu=zc` is inert but required by the
fit tool. Presentation is proved: the original head on presented `zc`
must reproduce dumped logits within 2e-3. `--neg-rejected` is always
passed (continue-only frames; rejected items are never made positives —
the current labeller's reject vocabulary rarely triggers negative-only
items: fit2 smoke had 0). Export reuses `derive_eos_ckpt.py`
(`replace_head`/`tree_diff`): whole-checkpoint bit-exact proof outside
the two EOS tensors (optimiser carried verbatim), head tensors checked
against the INPUT head dict (values + both dtypes), source sha256
before/after. Adapter/replay/derive modules are located via
`--eos-next-dir` / `$UPB_EOS_NEXT_DIR` / repo `experiments/r9/next`
(small pure mirrors of the adapter helpers are the single-file fallback;
replay and derive are required, never reimplemented). `DEFAULT_SHIFTS`
sign **verified in `eos_replay.stop_frame`**: the shift is ADDED to
every logit (`v+shift > threshold`), positive = earlier stop; the grid
is extended to +4.0 (0.5 steps) to cover refit-scale bias moves.

**Usage (verified by `--help` + the smokes below; CPU via worker `cpu.sh`,
dumps are coordinator-queued GPU entries).**

```bash
# 0) optional: build a dump entry command (or use --dry-run to print it)
eos_repair.py dump --evaluator EVAL.py --checkpoint CKPT --panel PANEL.jsonl \
  --out DUMP_DIR --cfg 2 --seed 11 --lang-mode true --cpe-root CPE \
  --weights ema --model-dir M --pocket-root P --phoneme-root PH [--dry-run]
# 1) diagnose the served head, fit+replay only
#    (exit 0 HEALTHY/SKIP-REPAIR, 3 PATHOLOGY, 4 inconclusive/integrity)
eos_repair.py diagnose --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --head head_orig.pt --out diagnose.json
# 2) label dumped items if needed (eos_label_dump subprocess)
eos_repair.py label --dump DUMP_S11 --dump DUMP_FR --out ITEMS.jsonl
# 3) fit (new --out-dir; head_refit.pt + fit_receipt.json)
eos_repair.py fit --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --head head_orig.pt --out-dir FIT_DIR --l2 1e-3
# 4) validate refit vs served (two-level paired gate; exit 0 PASS / 4 otherwise;
#    --head-orig proof required for PASS; --regime-pathological from diagnose)
eos_repair.py validate --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --head-refit FIT_DIR/head_refit.pt --head-orig head_orig.pt \
  --regime-pathological s11r --out validate.json
# 5) export the derived checkpoint — REQUIRES fit + passing validate receipts
#    bound by head sha256 and cfg (source never overwritten)
eos_repair.py export --checkpoint CKPT --out-dir DERIVED_DIR --head-refit FIT_DIR/head_refit.pt \
  --weights ema --fit-receipt FIT_DIR/fit_receipt.json \
  --validate-receipt validate.json --diagnose-receipt diagnose.json
#    (--override-validate-fail is the only escape from a non-pass validate,
#     and is stamped into valid_for)
# or all of it: pipeline (label stage ONLY when --items is not given; an
# explicit missing --items path exits 2; --weights/--head-set validated
# upfront against each other and the dump metas; head extracted from
# --checkpoint when --head is absent)
eos_repair.py pipeline --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --checkpoint CKPT --weights ema --out-dir WORK
```

**I/O.** Every JSON/text output this tool writes (receipts,
derivation/config/index, fit labels/stems/log, extracted heads) refuses
to overwrite (exit 6) and is written atomically (tmp + fsync + replace);
receipts carry streamed sha256 of inputs/outputs, this tool, and
`eos_replay.py`/`eos_fit_adapter.py`/`derive_eos_ckpt.py` from the
resolved next dir. Worker receipts carry host paths and phase timings —
runtime artifacts, not files to commit raw to the public repo.
`diagnose` → `upb-eos-repair-diagnose/1` (per-regime dump/index/meta
hashes + enriched valid_for, head proof, tables all/by-language,
labelled share, items-filter drops, pooled raw **and**
unique-by-filename counts, gates, verdict). `fit` →
`FIT_DIR/{head_refit.pt, fit_receipt.json (upb-eos-repair-fit/1: dump
dirs + index/meta hashes, enriched valid_for, l2, items per
split/language, crossing drops, labelled shares, presented-by-language,
prove maxima, fit-tool command/log/meta, head cosine/biases, pooled
screen, phase costs), d1/{dump,labels_fit.json,stems.json},
fit_tool.log}`. `validate` → `upb-eos-repair-validate/1` (per-regime
screens verbatim, pooled screen + pooled bias shift, paired gate table,
coverage by language + duration range). `export` → derived dir
`{checkpoint_NNNNNN.pt, config.json, checkpoint_NNNNNN.json,
derivation.json (upb-eos-head-derivation/2), receipt.json
(upb-eos-repair-export/1: parent→repaired lineage, valid_for incl.
coverage contract, gate summaries with receipt hashes, phase costs)}`.
`pipeline` → `WORK/{pipeline_receipt.json, diagnose.json, items.jsonl?,
head_orig.pt?, fit/, validate.json, export/}`.

**Gates** (`premature = early+empty`, disjoint classes in
`eos_replay.classify`; verdict precedence FAIL > USE_BIAS_ONLY >
INCONCLUSIVE > PASS; all comparisons paired on the common judged replay
set, de-duplicated by filename — repeat seeds are clustered trials).

| mode | gate | pass | fail |
|---|---|---|---|
| diagnose | every regime (fit+replay): judged > 0 AND never-rate ≤ 0.01 AND premature-rate ≤ 0.02 (caps-equivalent never+late reported, not gated) | `EOS_HEALTHY` exit 0 | `EOS_PATHOLOGY` exit 3; no judged / proof fail → exit 4 |
| fit | strict join clean after drops, head reproduces dumped AND presented logits ≤ 2e-3, fit rc 0 finite non-zero head; `--l2` fixed beforehand (default 1e-3, recorded) | `COMPLETE` exit 0 | exit 4 `FAILED` (failed head moved aside) |
| validate coverage | per regime unique judged ≥ 30 AND labelled_share ≥ 0.50; pooled unique ≥ 80 | — | `INCONCLUSIVE` exit 4 (distinct status, not FAIL) unless `--allow-unjudged-regime` recorded |
| validate premature | per regime: point ≤ 0.05 AND CP-lower(95%) ≤ 0.02 AND paired non-regression vs served (net new ≤ max(1, ⌊0.02n⌋), exact McNemar harm p > 0.05); pooled: point ≤ 0.03 AND CP-upper(95%) ≤ 0.08 | — | hard FAIL (catastrophe/paired), pooled point/CI hard-fail only at covered n |
| validate never/good | per regime never-rate ≤ 0.01 AND refit never ≤ served never; pathological: paired Δgood ≥ +0.10 with McNemar gain p < 0.05; healthy: Δgood ≥ −0.02; ≥1 pathological significant gain required | `PASS` exit 0 (also needs `--head-orig` proof) | `FAIL` exit 4 |
| validate bias-only | ONE pooled shift on pooled fit split (grid to +4); compared only if bias-only itself passes pooled premature/never gates; refit must lead by pooled Δgood ≥ +0.02 | — | `USE_BIAS_ONLY` exit 4 (recorded; prefer the 1-parameter shift) |
| export | fit+validate receipts required, head sha256 matches both, `--cfg` == fit valid_for.cfg, validate pass=True (or stamped `--override-validate-fail`), supplied diagnose == EOS_PATHOLOGY, whole-checkpoint diff outside EOS tensors empty, head == input head (values+dtypes) | `COMPLETE` exit 0 | refusal exit 4 before/without publishing config+index |

**Limits.** A refitted head is valid for ONE checkpoint sha256, ONE
weight set, ONE serving cfg/threshold/countdown/lang-mode — recorded in
`valid_for` (null + reason where dump metas do not record a field),
`never_a_training_parent`; regenerating it needs a fresh fit per
checkpoint/weights/regime from that generation's own dumps and head
(Neon Q4: branch from the un-repaired anchor, never from a repaired
checkpoint). **Coverage contract:** `valid_for.covered_languages` lists
only languages with judged_replay_unique ≥ 15, labelled_share ≥ 0.50,
per-language catastrophe guard passing and never_rate ≤ 0.01; the rest
are `unvalidated_languages` with reasons (`LOW_LABEL_COVERAGE` etc.).
`held_out_languages_checked` names held-out-from-fit languages passing
the guardrail (judged ≥ 20, share ≥ 0.50, never == 0, Δpremature ≤
+0.02, Δgood ≥ −0.02); without one, `scope=CLOSED_LANGUAGE_SET_ONLY`.
`validated_duration_range_s=[p05,p95]` (judged replay items; duration =
item `end_max`, fallback dump frames/12.5) bounds claimed lengths, and
`export_stage=CANDIDATE_PENDING_FREE_RUNNING_CONFIRM` always — offline
PASS is a candidate, never promotion. Repeat-seed pooled counts in
`fit2`-style screens (`n=83`) double-count one panel: pooled honest
denominators are unique-by-filename (fit2 pooled replay unique = 55).
Labeller selection bias is gated, not just reported (labelled_share
floors above; hi/xh ≈ 5% in the smoke). Offline replay is a screen, not
a result: free-running confirmation remains a separate coordinator step.
Diagnose gates on never-rate (late-but-always reads HEALTHY, reported as
caps-equivalent). Wrappers must evaluate derived dirs with the recorded
`--weights` (the pinned evaluator does not read `valid_for`).

**Costs.** Dump (GPU, coordinator entry): historical Mixed23 rate
≈70 GPU-min per 1,242 trajectories (≈3.4 GPU-s/item); measure per entry.
Label: CPU recogniser minutes per panel. Fit+validate+export: CPU
seconds-to-minutes (smoke fit total 9.0 s for 504 trajectories).

**Tests.** `python3 -m pytest -q tests/test_eos_repair.py` (45: import
without torch; CLI help incl. new flags; adapter import/mirror agreement;
crossing/duplicate/split_of hardening; presented-npz identity + proof;
CP bounds at n=20/29/55/80 and exact McNemar; diagnose gates incl.
premature=early+empty and confirm exclusion; validate two-level gate
PASS/FAIL/INCONCLUSIVE boundaries, dedupe, USE_BIAS_ONLY incl. pooled
CLI selection; pipeline exit-2/upfront-weight checks; export binding
refusals incl. cfg/head-sha/validate-pass/diagnose and the stamped
override; coverage contract pure test).

**Example (worker CPU smokes, 2026-12-17, dgx;
`reviews/20261217_eosrepair_tool/REPORT.md`).** `diagnose` (new gate,
fit+replay only) on EOSDUMP-B3500 s11r+s29r+fr11: **EOS_PATHOLOGY
exit 3** (s11r judged 55, never 9.1%, premature 3.6%; s29r never 14.3%;
fr never 1.9% — all fail); pooled raw 316 items vs unique-by-filename
188. `fit` reproduced coordinator `fit2` exactly (161 presented, cosine
0.64468, identical screen). `validate` of fit2 under the Q2 gate:
**INCONCLUSIVE exit 4** — no hard gate fails (premature CP-lowers
0.18%/0.20% ≤ 2%, Δgood +0.66/+0.64 significant, never 0), but coverage
floors unmet (per-regime unique 29/28/26 < 30, labelled shares
0.47/0.45 < 0.50 on the multi-lang regimes, pooled unique 58 < 80,
pooled premature CP-upper 10.5% > 8% recorded as underpowered) and no
pooled bias shift qualified. fit2 is therefore eligible for widened
panels or coordinator-override free-running confirmation, not auto-PASS
and not discarded as FAIL. **Place:** the sanctioned end-of-training EOS
repair for a promoted checkpoint candidate, after ordinary generation
readouts and before any release export; never a training parent, never
a substitute for free-running confirmation.

## Developer guide

**Pure vs torch.** Dev-machine pure: §§1–4, core of 5–7, 9–11 paired (needs `stit.paired`
importable), pure cores of 8–9. Worker/queue: `cfg_tomography` GPU loop,
`split_loss_eval._run_gpu`, real-checkpoint torch loading in 5, all `run.sh` work.
Run tests by file (`docs/testing.md`, never bare pytest on dev):

```bash
python3 -m pytest -q tests/test_phonetic_coverage.py tests/test_dataset_profile.py \
  tests/test_dataset_selection.py tests/test_dataset_registry.py tests/test_weight_delta.py \
  tests/test_retention_curves.py tests/test_eos_offline_roc.py tests/test_cfg_tomography.py \
  tests/test_split_loss_eval.py tests/test_stage0_audio.py tests/test_nc1_paired_recognition.py \
  tests/test_capability_atlas.py tests/test_transfer_matrix.py tests/test_acquisition_cost.py \
  tests/test_exposure_replay.py tests/test_exposure_audit2.py tests/test_challenge_generator.py \
  tests/test_eos_temporal_stress.py tests/test_artifact_index.py tests/test_activation_analysis.py
```

**Conventions.** Docstring-first (contract, formulas, deviations, unverified list
in docstring+`--help`; update here in same commit). Deterministic sorted output,
no timestamps/host paths; fail closed (reason codes, `null`≠0, INCONCLUSIVE≠pass).
Reuse: sibling coverage segmentation, STIT paired core, `objective3` loss, pinned
evaluator monkeypatched never edited. Synthetic fixtures first (`.npz`, fake
loss/STIT, tiny manifests/WAVs); real weights/audio on workers only via queues.

**Deploy.** Symmetric deployment + hash/fingerprint verification + idle-tree rule:
AGENTS.md §11/`docs/STANDALONE.md` (linked, not restated). Versioned specs live in
`reviews/<date>_.../`; first worker run of any wrapper = ONE entry, read outputs.

**Change a tool:** docstring contract → code → tests failing on defective form →
verify flags by `--help`, examples by running → update this file (label, how,
usage, schemas, limits, tests, quoted receipt example, place) in same commit.
Plans elsewhere (`PLAN.md`/`STATE.md`); substantive trainer/evaluator/selection
changes need independent source-reading review (`docs/REVIEW_POLICY.md`).

===== FILE 4 eos_replay screen semantics: experiments/r9/next/eos_replay.py (stop_frame/table/screen excerpts) =====
#!/usr/bin/env python3
"""Exact offline replay of the evaluator's stop rule, labels for a head refit, and the screen that compares a
bias-only shift with a refitted head. Pure Python (no model code).

Why replay is exact: in the pinned generation loop the EOS logit is read from the state and never fed back (it does
not change the latents or the random draws before the stop). So on a trajectory generated with the head silenced
(threshold never reached), the stop frame under ANY head or threshold is the first frame at which the rule fires,
and the audio up to that frame is identical to what a free-running generation with that head would have produced.
A trajectory that DID stop is censored: only rules that fire no later than its own stop can be replayed on it.

The rule, in the evaluator's order (`generate`): at frame t the logit v_t is read; if v_t > threshold and no
countdown is running, countdown := eos_countdown; a running countdown > 0 is decremented; if it is 0 the loop ends
BEFORE frame t is kept. The output therefore holds t frames (0 when the rule fires at the first frame with
countdown 1: an empty output, counted separately and never as a good stop).

Stored traces are rounded to 3 decimals: a logit within 0.0005 of the threshold is AMBIGUOUS and reported, not decided.
Frame rate 12.5 Hz (80 ms).

Classes of a stop against the labelled content end (seconds; `end_min` <= `end_max`, both from the audio):
  empty      no frame kept
  early      stop time < end_min - early_margin_s     (speech cut)
  good       otherwise, up to end_max + late_margin_s
  late       stop time > end_max + late_margin_s
  never      the rule did not fire inside the trajectory (frame cap)
usage (screen of bias shifts on dumped or capped trajectories):
  eos_replay.py screen ITEMS.jsonl OUT.json [--threshold -1] [--countdown 1] [--shifts -3,-2.5,...] [--logits rounded|exact]
ITEMS.jsonl: one object per trajectory: id, split (fit / replay), language, group (free label, e.g. capped / stopped),
logits (list), censored_at (frames kept by the original run, or null when the head was silenced), end_min, end_max
(null when the item was rejected by the labeller), reject (reason or null)."""
from __future__ import annotations

import json
import os
import sys

FPS = 12.5
ROUND_EPS = 0.0005


def stop_frame(logits, threshold: float, countdown: int = 1, shift: float = 0.0, rounded: bool = False):
    """-> (frames kept, fired, ambiguous). `shift` is added to every logit (a bias change of the head)."""
    cd, amb = -1, False
    for t, v in enumerate(logits):
        v = v + shift
        if rounded and abs(v - threshold) <= ROUND_EPS and cd < 0:
            amb = True
        if v > threshold and cd < 0:
            cd = int(countdown)
        if cd > 0:
            cd -= 1
        if cd == 0:
            return t, True, amb
    return len(logits), False, amb


def replay(item: dict, threshold: float, countdown: int = 1, shift: float = 0.0, logits=None, rounded: bool = False) -> dict:
    """Stop of one trajectory under a rule. -> {"frames", "fired", "status"}; status "censored" when the trajectory
    stopped earlier than this rule would (nothing can be said), "ambiguous" when rounding decides."""
    lg = item["logits"] if logits is None else logits
    frames, fired, amb = stop_frame(lg, threshold, countdown, shift, rounded)
...
    for row in out.values():
        for k in ("empty", "early", "good", "late", "never"):
            row[k + "_rate"] = round(row[k] / row["judged"], 4) if row["judged"] else None
    return out


def choose_shift(fit_items: list[dict], shifts: list[float], threshold: float, countdown: int, max_early: float = 0.02, rounded: bool = False,
                 min_judged: int = 100, max_unjudged_share: float = 0.5, max_early_per_language: float = 0.05, min_language_judged: int = 10) -> dict:
    """The D1 selection rule on a RECORDED grid: among the shifts whose early + empty rate on the fit items is at most
    `max_early`, the one with the lowest late + never rate (ties: the smallest absolute shift). The whole grid is
    returned; a grid in which no shift qualifies returns chosen = None (nothing is relaxed). A shift is eligible only
    if at least `min_judged` fit items could be judged under it and at most `max_unjudged_share` of the fit items
    could not (rejected, censored or ambiguous): a selection from a handful of items is not a selection.
    Further conditions: (a) the fit items must be head-silenced trajectories (`censored_at` null): on stopped
    trajectories different shifts are judged on different items, so their rates are not comparable; a fit set with a
    censored item selects nothing; (b) the early + empty rate must also hold PER LANGUAGE (`max_early_per_language`,
    for every language with at least `min_language_judged` judged items): a pooled rate hides a language whose
    speech is cut. With 100 items and no early stop the one-sided 95 % upper bound of the early rate is 3 %; the
    free-running confirmation on other items, not this screen, is what establishes the rate."""
    if any(it.get("censored_at") is not None for it in fit_items):
        return {"grid": [], "chosen": None, "max_early": max_early, "min_judged": min_judged, "max_unjudged_share": max_unjudged_share,
                "refused": "the fit split holds stopped (censored) trajectories: select on head-silenced dumps only"}
    lang_ok = {}
    grid = []
    for s in shifts:
        row = table(fit_items, lambda it, s=s: replay(it, threshold, countdown, s, rounded=rounded))["all"] if fit_items else None
        if not row or not row["judged"]:
            grid.append({"shift": s, "judged": 0})
            continue
        by = table(fit_items, lambda it, s=s: replay(it, threshold, countdown, s, rounded=rounded), key=lambda it: str(it.get("language")))
        worst = {lg: round((r["early"] + r["empty"]) / r["judged"], 4) for lg, r in by.items() if r["judged"] >= min_language_judged}
        lang_ok[s] = all(v <= max_early_per_language for v in worst.values())
        grid.append({"shift": s, "judged": row["judged"], "early_or_empty": round((row["early"] + row["empty"]) / row["judged"], 4),
                     "late_or_never": round((row["late"] + row["never"]) / row["judged"], 4), "not_judged": row["n"] - row["judged"],
                     "early_or_empty_by_language": worst})
    ok = [g for g in grid if g.get("judged", 0) >= min_judged and g["not_judged"] <= max_unjudged_share * (g["judged"] + g["not_judged"])
          and g["early_or_empty"] <= max_early and lang_ok[g["shift"]]]
    best = min(ok, key=lambda g: (g["late_or_never"], abs(g["shift"]))) if ok else None
    return {"grid": grid, "chosen": None if best is None else best["shift"], "max_early": max_early, "min_judged": min_judged, "max_unjudged_share": max_unjudged_share}


def screen(items: list[dict], threshold: float, countdown: int, shifts: list[float], heads: dict | None = None, rounded: bool = False, **selection) -> dict:
    """Bias-only baseline (shift chosen on the fit split, read on the replay split) next to any refitted head
    (`heads`: name -> {item id: logits under that head}), per language and per group. A candidate is read on the
    replay split only; the fit split is shown for the size of the fit-to-replay gap."""
    fit = [it for it in items if it.get("split") == "fit"]
    rep = [it for it in items if it.get("split") == "replay"]
    sel = choose_shift(fit, shifts, threshold, countdown, rounded=rounded, **selection)
    rules = {"served": lambda it: replay(it, threshold, countdown, rounded=rounded)}
    if sel["chosen"] is not None:
        rules["bias_only"] = lambda it: replay(it, threshold, countdown, sel["chosen"], rounded=rounded)
    for name, per_item in (heads or {}).items():
        missing = [it["id"] for it in items if it["id"] not in per_item]
        if missing:
            raise ValueError(f"head {name!r} has no logits for {len(missing)} items (first: {missing[:3]})")
        rules[name] = lambda it, per_item=per_item: replay(it, threshold, countdown, logits=per_item[it["id"]])
    out = {"schema": "upb-eos-replay-screen/1", "threshold": threshold, "countdown": countdown, "bias_selection": sel,
           "rejection_audit": {"fit": rejection_audit(fit), "replay": rejection_audit(rep)}, "candidates": {}}
    for name, rule in rules.items():
        out["candidates"][name] = {split: {"all": table(rows, rule)["all"] if rows else None,
                                           "by_language": table(rows, rule, key=lambda it: str(it.get("language"))),
                                           "by_group": table(rows, rule, key=lambda it: str(it.get("group")))}
                                   for split, rows in (("fit", fit), ("replay", rep))}
    return out


END OF INPUT
