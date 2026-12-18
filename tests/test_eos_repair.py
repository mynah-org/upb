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
        "A": {"all": _row(100, never=1, early=2, late=10, good=87), "labelled_share": 0.9},
        "B": {"all": _row(50, never=0, early=1, late=0, good=49), "labelled_share": 0.9}})
    assert healthy["verdict"] == "EOS_HEALTHY" and healthy["recommendation"] == "SKIP-REPAIR"
    assert healthy["regimes"]["A"]["caps_equivalent_rate"] == 0.11  # reported, not gated
    assert healthy["regimes"]["A"]["premature_rate"] == 0.02

    never_fail = er.evaluate_diagnose({"A": {"all": _row(100, never=2, early=0, good=98), "labelled_share": 0.9}})
    assert never_fail["verdict"] == "EOS_PATHOLOGY" and not never_fail["healthy"]

    early_fail = er.evaluate_diagnose({"A": {"all": _row(100, never=0, early=3, good=97), "labelled_share": 0.9}})
    assert early_fail["verdict"] == "EOS_PATHOLOGY"


def test_evaluate_diagnose_premature_includes_empty():
    # empty (frame-0 stop) is disjoint from early in eos_replay.classify and
    # must count as premature: 3 empties / 100 fails the 2% diagnose gate
    # even with zero early.
    out = er.evaluate_diagnose({"A": {"all": _row(100, never=0, early=0, empty=3, good=97), "labelled_share": 0.9}})
    assert out["verdict"] == "EOS_PATHOLOGY"
    assert out["regimes"]["A"]["premature_rate"] == 0.03
    assert out["regimes"]["A"]["premature_count"] == 3


def test_evaluate_diagnose_inconclusive_and_per_language_not_gated():
    unjudged = er.evaluate_diagnose({"A": {"all": _row(100, good=100), "labelled_share": 0.9},
                                     "B": {"all": _row(0), "labelled_share": 0.9}})
    assert unjudged["verdict"] == "EOS_INCONCLUSIVE"
    assert er.evaluate_diagnose({})["verdict"] == "EOS_INCONCLUSIVE"
    # a small language with a bad early rate does not gate the regime verdict
    # (documented scope: regime-level judged rates; per-language rows reported)
    lang_bad = er.evaluate_diagnose({"A": {
        "all": _row(100, never=0, early=1, good=99), "labelled_share": 0.9,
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
    specs = _specs_plan([("good", "fit")] * 12 + [("good", "replay")] * 12)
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
    assert reg["table"]["all"]["judged"] == 24 and reg["table"]["all"]["good"] == 24
    assert body["items_filter"]["n_after"] == 24
    assert body["pooled"]["unique_by_filename"]["n_items"] == 24


def test_diagnose_pathology_cli(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 11 + [("good", "replay")] * 11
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
    assert body["gates"]["regimes"]["s11r"]["never_rate"] == 0.0833
    assert body["regimes"]["s11r"]["table"]["by_language"]["fr"]["never"] == 2


def test_diagnose_excludes_confirm_split(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 12 + [("good", "replay")] * 12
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
    assert body["regimes"]["s11r"]["table"]["all"]["judged"] == 24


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
    plan = [("good", "fit")] * 12 + [("good", "replay")] * 12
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
    assert body["pooled"]["raw"]["n_items"] == 48
    assert body["pooled"]["unique_by_filename"]["n_items"] == 24
    assert body["pooled"]["unique_by_filename"]["n_deduped_repeat_seeds"] == 24


def test_diagnose_wrong_head_is_integrity_failure(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 12 + [("good", "replay")] * 12)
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
    specs = _specs_plan([("good", "fit")] * 12 + [("good", "replay")] * 12)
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
        "fit_labelled_by_language": {"fr": 10},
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
        "valid_for": {"checkpoint_sha256": source_sha, "weights": "ema", "cfg": cfg,
                      "threshold": -1.0, "countdown": 1},
        "prove_status": "PROVEN",
        "head_refit": {"sha256": val_head_sha if val_head_sha is not None else head_sha},
        "coverage": {"languages": {"fr": {"judged_replay_unique": 20, "n_replay_items": 22,
                                          "labelled_share": 0.9, "premature_count": 0,
                                          "premature_rate": 0.0, "never_count": 0, "never_rate": 0.0,
                                          "delta_good": 0.5, "delta_premature": 0.0}},
                     "validated_duration_range_s": [1.0, 5.0],
                     "duration_source": "test fixture"},
    }
    diag_body = {"schema": er.SCHEMA_DIAGNOSE, "verdict": diagnose_verdict,
                 "valid_for": {"checkpoint_sha256": source_sha, "weights": "ema", "cfg": cfg,
                               "threshold": -1.0, "countdown": 1}}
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
        "de": {"judged_replay_unique": 35, "labelled_share": 0.8, "premature_count": 0,
               "premature_rate": 0.0, "never_count": 0, "never_rate": 0.0,
               "delta_good": 0.0, "delta_premature": 0.01},
    }, "validated_duration_range_s": [0.5, 9.0]}}
    cov = er.coverage_contract(fit_body, val_body)
    assert cov["covered_languages"] == ["de", "fr"]
    assert cov["unvalidated_languages"] == {"it": "LOW_LABEL_COVERAGE"}
    assert cov["held_out_languages_checked"] == ["de"]  # in validate, absent from fit-presented
    assert cov["scope"] == "HELD_OUT_GUARDRAIL_PASSED"
    assert cov["export_stage"] == er.EXPORT_STAGE


# ------------------------------------------------- Neon #6b regressions (B1-B7)

def test_validate_empty_counts_as_premature():
    # empty (frame-0 stop) must gate as premature in validate too
    items = _vitems(90, "late", lambda i: "empty" if i < 6 else "good")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["regimes"]["R"]["refit"]["premature"] == 6
    assert out["verdict"] == "FAIL"  # point 6.7% > 5% at covered n


def test_validate_paired_premature_nonregression_alone():
    # n=120, 5 new premature: point 4.2% and CP-lower pass, but net_new=5 >
    # limit ceil(0.03*120)=4 and McNemar harm p=0.031 -> paired gate alone fails
    items = _vitems(120, "late", lambda i: "early" if i < 5 else "good")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["verdict"] == "FAIL"
    assert any("paired premature" in r for r in out["regimes"]["R"]["hard_fail_reasons"])
    assert out["regimes"]["R"]["checks"]["premature_point_le_0.05"] is True


def test_validate_pathological_mcnemar_fails_despite_delta():
    # delta_good = +0.10 exactly but 5 gains vs 2 losses is not significant
    def served(i):
        return "good" if i in (0, 1) else "late"
    def refit(i):
        return "good" if i in (2, 3, 4, 5, 6) else "late"
    items = _vitems(30, served, refit)
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["regimes"]["R"]["delta_good"] == 0.1
    assert out["verdict"] == "FAIL"
    assert any("caps-pathological" in r for r in out["regimes"]["R"]["hard_fail_reasons"])


def test_validate_pooled_premature_fails_at_covered_n():
    items = _vitems(90, "late", lambda i: "early" if i < 3 else "good")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["verdict"] == "FAIL"
    assert any("pooled premature point" in r for r in out["pooled"]["hard_fail_reasons"])


def test_validate_never_not_worse_than_served():
    def served(i):
        return "good" if i == 0 else "late"
    def refit(i):
        return "never" if i == 0 else "good"
    items = _vitems(100, served, refit)
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["regimes"]["R"]["checks"]["never_rate_le_0.01"] is True  # 1/100 = 1%
    assert out["verdict"] == "FAIL"
    assert any("never 1 > served never 0" in r for r in out["regimes"]["R"]["hard_fail_reasons"])


def test_validate_screen_denominator_parity():
    items = _vitems(90, "late", "good")
    out = er.evaluate_validate({"R": _vregime(items, screen_judged=999)})
    assert out["verdict"] == "FAIL"
    assert any("denominator" in r or "screen refit" in r for r in out["regimes"]["R"]["hard_fail_reasons"])


def test_validate_b1_unjudged_regime_is_inconclusive_not_fail():
    out = er.evaluate_validate({"R": _vregime([], pathological=True)})
    assert out["regimes"]["R"]["status"] == "INCONCLUSIVE"
    assert out["verdict"] == "INCONCLUSIVE"
    out2 = er.evaluate_validate({"R": _vregime([], pathological=True)}, allow_unjudged_regime=True)
    assert out2["regimes"]["R"]["status"] == "SKIPPED_ALLOW_UNJUDGED"
    # n=3 pathological with perfect gains: McNemar p=0.125 must NOT hard-fail pre-coverage
    items = _vitems(3, "late", "good")
    out3 = er.evaluate_validate({"R": _vregime(items)})
    assert out3["regimes"]["R"]["status"] == "INCONCLUSIVE"
    assert out3["regimes"]["R"]["hard_fail_reasons"] == []


def test_validate_labelled_share_covered_and_raw_floors():
    items = _vitems(90, "late", "good")
    d = _vregime(items)
    d["labelled_share_covered"] = 0.4
    d["labelled_share_raw"] = 0.9
    out = er.evaluate_validate({"R": d})
    assert out["regimes"]["R"]["status"] == "INCONCLUSIVE"
    d2 = _vregime(items)
    d2["labelled_share_covered"] = 0.9
    d2["labelled_share_raw"] = 0.3  # below raw 0.35 selection-bias floor
    out2 = er.evaluate_validate({"R": d2})
    assert out2["regimes"]["R"]["status"] == "INCONCLUSIVE"
    assert any("raw" in r for r in out2["regimes"]["R"]["coverage_reasons"])


def test_validate_healthy_delta_floor_one_over_n():
    # n=40: one net good->late flip is allowed (-max(0.02, 1/40) = -0.025)
    items = _vitems(40, "good", lambda i: "good" if i < 39 else "late")
    out = er.evaluate_validate({"R": _vregime(items, pathological=False)})
    assert out["regimes"]["R"]["checks"]["delta_good_ge_floor"] is True
    assert out["regimes"]["R"]["status"] == "PASS"  # regime itself passes at n=40
    assert out["verdict"] == "INCONCLUSIVE"  # pooled <60 and no pathological regime


def test_validate_precedence_inconclusive_over_use_bias_only():
    items = _vitems(90, "good", "good", bias="good")
    out = er.evaluate_validate({"R": _vregime(items, pathological=False)},
                               pooled_bias_items=items, pooled_bias_shift=1.0)
    assert out["bias_only"]["verdict_use_bias_only"] is True
    assert out["verdict"] == "INCONCLUSIVE"  # FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS


def test_validate_bias_extended_grid_and_per_regime_safety():
    # bias prem=0 pooled but breaks the second regime -> safety fails, no USE_BIAS_ONLY
    a = _vitems(45, "late", "good", bias="good", start=0)
    b = _vitems(45, "good", "good", bias=lambda i: "early" if i < 10 else "good", start=100)
    for it in a:
        it["_regime"] = "A"
    for it in b:
        it["_regime"] = "B"
    out = er.evaluate_validate(
        {"A": _vregime(a), "B": _vregime(b, pathological=False)},
        pooled_bias_items=a + b, pooled_bias_shift=2.5)
    assert out["bias_only"]["passes_safety_gates"] is False
    assert out["bias_only"]["per_regime_safety"]["B"]["passes"] is False
    assert out["verdict"] != "USE_BIAS_ONLY"


def test_coverage_contract_failure_branches():
    fit_body = {"fit_labelled_by_language": {"fr": 10}}
    def lang(judged, share=0.9, prem_n=0, never_n=0, dgood=0.5, dprem=0.0):
        return {"judged_replay_unique": judged, "labelled_share": share,
                "premature_count": prem_n, "premature_rate": (prem_n / judged if judged else None),
                "never_count": never_n, "never_rate": (never_n / judged if judged else None),
                "delta_good": dgood, "delta_premature": dprem}
    val_body = {"coverage": {"languages": {
        "fr": lang(20),
        "aa": lang(25, prem_n=2),                    # 8% premature: AND-guard fails
        "bb": lang(20, never_n=1),                   # never_rate 5%
        "cc": lang(10),                              # insufficient judged
        "ff": lang(20, dgood=-0.5),                  # good-rate collapse
        "dd": lang(30, dgood=-0.3),                  # held-out regression
        "ee": lang(30, dgood=0.0, dprem=0.01),       # held-out pass
    }, "validated_duration_range_s": [1.0, 5.0]}}
    cov = er.coverage_contract(fit_body, val_body)
    assert "aa" not in cov["covered_languages"]
    assert cov["unvalidated_languages"]["aa"] == "CATASTROPHE_GUARD_FAILED"
    assert cov["unvalidated_languages"]["bb"] == "NEVER_GUARD_FAILED"
    assert cov["unvalidated_languages"]["cc"] == "INSUFFICIENT_JUDGED_REPLAY"
    assert cov["unvalidated_languages"]["ff"] == "GOOD_REGRESSION_GUARD_FAILED"
    assert cov["held_out_guardrail_failed_languages"] == ["bb", "dd", "ff"]  # all held-out regressors
    assert cov["held_out_languages_checked"] == ["ee"]
    assert cov["scope"] == "HELD_OUT_GUARDRAIL_FAILED"  # any held-out failure dominates a pass
    assert cov["covered_languages"] == ["ee", "fr"]


def test_diagnose_minimum_floor_blocks_healthy():
    # judged=1 good of 100: thin evidence must not read EOS_HEALTHY
    out = er.evaluate_diagnose({"A": {"all": _row(1, good=1), "labelled_share": 0.01}})
    assert out["verdict"] == "EOS_INCONCLUSIVE"
    # caps vs premature kinds are distinguished
    caps = er.evaluate_diagnose({"A": {"all": _row(100, never=5, good=95), "labelled_share": 0.9}})
    assert caps["verdict"] == "EOS_PATHOLOGY" and caps["pathology_kind"] == "caps"
    prem = er.evaluate_diagnose({"A": {"all": _row(100, early=3, good=97), "labelled_share": 0.9}})
    assert prem["pathology_kind"] == "premature"


def _edit_json(path, fn):
    body = json.loads(Path(path).read_text())
    fn(body)
    Path(path).write_text(json.dumps(body), encoding="utf-8")
    return body


def test_export_binding_mismatches(tmp_path):
    pytest.importorskip("torch")
    src, ckpt, _ck, head = _export_fixture(tmp_path)
    src_sha = er.sha256_streamed(ckpt)

    def fresh(tag, **kw):
        d = tmp_path / tag
        d.mkdir()
        return _export_receipts(d, head, src_sha, **kw)

    def attempt(tag, fit_p, val_p, diag_p, **kw):
        args = dict(source_dir=str(src), step=500, out_dir=str(tmp_path / tag),
                    head_path=str(head), weights="ema",
                    fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                    diagnose_receipt_path=str(diag_p))
        args.update(kw)
        return er.run_export(**args)

    # fit head sha mismatch
    f1, v1, d1 = fresh("m1", fit_head_sha="0" * 64)
    with pytest.raises(ValueError, match="fit receipt head_refit"):
        attempt("o1", f1, v1, d1)
    # fit checkpoint sha mismatch
    f2, v2, d2 = fresh("m2")
    _edit_json(f2, lambda b: b["valid_for"].__setitem__("checkpoint_sha256", "1" * 64))
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        attempt("o2", f2, v2, d2)
    # fit weights mismatch
    f3, v3, d3 = fresh("m3")
    _edit_json(f3, lambda b: b["valid_for"].__setitem__("weights", "raw"))
    with pytest.raises(ValueError, match="weights"):
        attempt("o3", f3, v3, d3)
    # fit status not COMPLETE
    f4, v4, d4 = fresh("m4")
    _edit_json(f4, lambda b: b.__setitem__("status", "FAILED"))
    with pytest.raises(ValueError, match="COMPLETE"):
        attempt("o4", f4, v4, d4)
    # validate checkpoint/weights/cfg/threshold mismatches
    for tag, key, val in (("m5", "checkpoint_sha256", "2" * 64), ("m6", "weights", "raw"),
                          ("m7", "cfg", 3.0), ("m8", "threshold", -2.0), ("m9", "countdown", 2)):
        fx, vx, dx = fresh(tag)
        _edit_json(vx, lambda b, k=key, v=val: b["valid_for"].__setitem__(k, v))
        with pytest.raises(ValueError):
            attempt("o" + tag, fx, vx, dx)
    # diagnose checkpoint mismatch
    f10, v10, d10 = fresh("m10")
    _edit_json(d10, lambda b: b["valid_for"].__setitem__("checkpoint_sha256", "3" * 64))
    with pytest.raises(ValueError, match="diagnose receipt"):
        attempt("o10", f10, v10, d10)
    # held-out guardrail failure refuses unless closed scope declared
    f11, v11, d11 = fresh("m11")
    _edit_json(v11, lambda b: b["coverage"]["languages"].__setitem__(
        "zz", {"judged_replay_unique": 30, "labelled_share": 0.9, "premature_count": 0,
               "premature_rate": 0.0, "never_count": 0, "never_rate": 0.0,
               "delta_good": -0.4, "delta_premature": 0.0}))
    with pytest.raises(ValueError, match="guardrail FAILED"):
        attempt("o11", f11, v11, d11)
    receipt, code = attempt("o11b", f11, v11, d11, closed_language_scope=["fr"])
    assert code == 0 and receipt["valid_for"]["scope"] == "CLOSED_LANGUAGE_SET_ONLY"
    assert receipt["valid_for"]["closed_language_scope"] == ["fr"]


def test_export_cli_and_extract_head_cli(tmp_path):
    pytest.importorskip("torch")
    src, ckpt, ck, head = _export_fixture(tmp_path)
    src_sha = er.sha256_streamed(ckpt)
    fit_p, val_p, diag_p = _export_receipts(tmp_path, head, src_sha)
    # extract-head CLI
    out_head = tmp_path / "extracted.pt"
    proc = _run_cli(["extract-head", "--checkpoint", str(ckpt), "--weights", "ema", "--out", str(out_head)])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    torch = pytest.importorskip("torch")
    got = torch.load(str(out_head), map_location="cpu", weights_only=False)
    assert torch.equal(got["weight"].flatten(), ck["ema"]["model.flow_lm.out_eos.weight"].flatten())
    # export CLI happy path + cfg mismatch exit 4
    proc = _run_cli(["export", "--checkpoint", str(ckpt), "--out-dir", str(tmp_path / "exp1"),
                     "--head-refit", str(head), "--weights", "ema",
                     "--fit-receipt", str(fit_p), "--validate-receipt", str(val_p),
                     "--diagnose-receipt", str(diag_p)])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert (tmp_path / "exp1" / "receipt.json").exists()
    proc = _run_cli(["export", "--checkpoint", str(ckpt), "--out-dir", str(tmp_path / "exp2"),
                     "--head-refit", str(head), "--weights", "ema", "--cfg", "1.5",
                     "--fit-receipt", str(fit_p), "--validate-receipt", str(val_p),
                     "--diagnose-receipt", str(diag_p)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    assert not (tmp_path / "exp2").exists()


def test_export_dtype_and_nan_head(tmp_path):
    torch = pytest.importorskip("torch")
    src = tmp_path / "train16"
    src.mkdir()
    ck = {"model": {"flow_lm.out_eos.weight": torch.tensor([[1.0, 2.0]]),
                    "flow_lm.out_eos.bias": torch.tensor([0.5])},
          "ema": {"model.flow_lm.out_eos.weight": torch.tensor([[9.0, 9.0]], dtype=torch.float16),
                  "model.flow_lm.out_eos.bias": torch.tensor([0.9], dtype=torch.float16)},
          "optimizer": {}, "step": 500}
    ckpt = src / "checkpoint_000500.pt"
    torch.save(ck, str(ckpt))
    (src / "config.json").write_text("{}", encoding="utf-8")
    (src / "checkpoint_000500.json").write_text("{}", encoding="utf-8")
    head = tmp_path / "head32.pt"
    torch.save({"weight": torch.tensor([[1.0, 3.0]]), "bias": torch.tensor([1.5])}, str(head))
    src_sha = er.sha256_streamed(ckpt)
    fit_p, val_p, diag_p = _export_receipts(tmp_path, head, src_sha)
    receipt, code = er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "exp16"),
                                  head_path=str(head), weights="ema",
                                  fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                                  diagnose_receipt_path=str(diag_p))
    assert code == 0
    derived = torch.load(str(tmp_path / "exp16" / "checkpoint_000500.pt"),
                         map_location="cpu", weights_only=False)
    assert derived["ema"]["model.flow_lm.out_eos.weight"].dtype == torch.float16
    assert derived["ema"]["model.flow_lm.out_eos.bias"].dtype == torch.float16
    assert derived["ema"]["model.flow_lm.out_eos.weight"].float().tolist() == [[1.0, 3.0]]
    # NaN head refuses (replace_head finite check) and publishes nothing usable
    bad = tmp_path / "head_nan.pt"
    torch.save({"weight": torch.tensor([[float("nan"), 1.0]]), "bias": torch.tensor([0.0])}, str(bad))
    with pytest.raises(Exception):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "expnan"),
                      head_path=str(bad), weights="ema",
                      fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p))


def _healthy_dump_items(tmp_path, name="s11r"):
    specs = _specs_plan([("good", "fit")] * 12 + [("good", "replay")] * 12)
    return _make_dump(tmp_path, name, specs), _write_items(tmp_path, specs)


def test_prepare_failure_modes(tmp_path):
    pytest.importorskip("torch")
    head = _write_head(tmp_path / "head_orig.pt")
    dump, items = _healthy_dump_items(tmp_path)
    out = tmp_path / "d.json"
    # duplicate dump-row ids across regimes (same dir under a second name)
    proc = _run_cli(["diagnose", "--dump", str(dump), "--regime", f"other={dump}",
                     "--items", str(items), "--head", str(head), "--out", str(out)])
    assert proc.returncode == 4 and not out.exists()
    # missing eos_dump.json
    dump2 = _make_dump(tmp_path, "nometa", _specs_plan([("good", "fit")] * 12 + [("good", "replay")] * 12), meta=False)
    specs2 = _specs_plan([("good", "fit")] * 12 + [("good", "replay")] * 12)
    proc = _run_cli(["diagnose", "--dump", str(dump2), "--items", str(_write_items(tmp_path, specs2, "i2.jsonl")),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 4
    # unexplained missing label (one item line removed)
    lines = items.read_text().splitlines()
    bad_items = tmp_path / "bad_items.jsonl"
    bad_items.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(bad_items),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 4
    # split_of mismatch (flip one item's split)
    rows = [json.loads(x) for x in lines]
    rows[0]["split"] = "replay" if rows[0]["split"] == "fit" else "fit"
    bad2 = tmp_path / "bad2.jsonl"
    bad2.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(bad2),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 4
    # language mismatch
    rows[0]["language"] = "de"
    bad3 = tmp_path / "bad3.jsonl"
    bad3.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(bad3),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 4


def test_diagnose_confirm_corrupt_npz_still_healthy(tmp_path):
    pytest.importorskip("torch")
    specs = _specs_plan([("good", "fit")] * 12 + [("good", "replay")] * 12
                        + [("never", "confirm")] * 3)
    dump = _make_dump(tmp_path, "s11r", specs)
    items = _write_items(tmp_path, specs)
    head = _write_head(tmp_path / "head_orig.pt")
    for i in range(len(specs) - 3, len(specs)):  # corrupt confirm trajectories
        (dump / "dump" / f"{i:05d}.npz").unlink()
    out = tmp_path / "diagnose.json"
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(items),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)


def test_validate_wrong_head_orig_integrity_cli(tmp_path):
    pytest.importorskip("torch")
    dump, items_p, _ho, head_refit = _validate_fixture(tmp_path, 30, 85)
    wrong = _write_head(tmp_path / "wrong_orig.pt", weight=(2.0, 0.0, 0.0, 0.0))
    out = tmp_path / "validate.json"
    proc = _run_cli(["validate", "--dump", str(dump), "--items", str(items_p),
                     "--head-refit", str(head_refit), "--head-orig", str(wrong),
                     "--regime-pathological", "s11r", "--out", str(out)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    assert json.loads(out.read_text())["verdict"] == "INTEGRITY_FAILED"


def test_validate_unknown_regime_name_exit2(tmp_path):
    pytest.importorskip("torch")
    dump, items_p, head_orig, head_refit = _validate_fixture(tmp_path, 30, 85)
    proc = _run_cli(["validate", "--dump", str(dump), "--items", str(items_p),
                     "--head-refit", str(head_refit), "--head-orig", str(head_orig),
                     "--regime-pathological", "typo-regime", "--out", str(tmp_path / "v.json")])
    assert proc.returncode == 2, (proc.stdout, proc.stderr)


def test_validate_bias_extended_grid_cli(tmp_path):
    # served logits need a +1.5..+2.5 shift to fire well: pattern crosses at
    # frame 13 only under a shift beyond the OLD +1.0 grid edge.
    pytest.importorskip("torch")
    pat = [-3.5] * 13 + [-2.0] * 12
    specs = _specs_plan([("late", "fit")] * 70 + [("late", "replay")] * 85)
    for s in specs:
        s["logits"] = pat
    dump = _make_dump(tmp_path, "s11r", specs)
    items_p = tmp_path / "items.jsonl"
    items_p.write_text("".join(json.dumps(r) + "\n" for r in _items(specs)), encoding="utf-8")
    head_orig = _write_head(tmp_path / "head_orig.pt")
    head_refit = _write_head(tmp_path / "head_refit.pt", bias=2.5)
    out = tmp_path / "validate.json"
    proc = _run_cli(["validate", "--dump", str(dump), "--items", str(items_p),
                     "--head-refit", str(head_refit), "--head-orig", str(head_orig),
                     "--regime-pathological", "s11r", "--out", str(out)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["pooled_bias_shift"] is not None and body["pooled_bias_shift"] >= 1.5
    assert body["verdict"] == "USE_BIAS_ONLY"  # bias shift is equally perfect here


def _make_dump_timed(tmp_path, name, specs, sha="cafe" * 16):
    """Dump whose z carries a time feature (col1 = t/T) beside the logit
    column, so a refit can learn a time-based stop the dumped head lacks."""
    dump = tmp_path / name
    (dump / "dump").mkdir(parents=True)
    index = []
    pat_late = [-2.0] * 13 + [-1.5] * 9 + [0.0] * 3
    for i, s in enumerate(specs):
        logits = np.asarray(pat_late if s["kind"] == "late" else [-2.0] * 25, dtype="float32")
        z = np.zeros((25, 4), dtype="float32")
        z[:, 0] = logits
        z[:, 1] = np.arange(25) / 24.0
        fn = f"dump/{i:05d}.npz"
        np.savez(dump / fn, z=z, logit=logits)
        index.append({"condition": "upb_true_cfg2", "filename": s["filename"], "seed": 11,
                      "language": s["language"], "speaker": s["speaker"], "ipa": s["ipa"],
                      "frames": 25, "file": fn, "wav_file": f"wav/{s['filename']}.wav"})
    (dump / "dump_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index), encoding="utf-8")
    (dump / "eos_dump.json").write_text(json.dumps({
        "schema": "upb-eos-dump/1", "status": "COMPLETE", "trajectories": len(specs),
        "effective_config": {"cfg": [2.0], "lang_modes": ["true"]},
        "checkpoint": {"sha256": sha, "weights": "ema", "step": 500,
                       "training": {"languages": ["fr"]}}}), encoding="utf-8")
    return dump


def test_pipeline_pathology_to_export_e2e(tmp_path):
    pytest.importorskip("torch")
    torch = pytest.importorskip("torch")
    specs = _specs_plan([("late", "fit")] * 38 + [("never", "fit")] * 2
                        + [("late", "replay")] * 81 + [("never", "replay")] * 4)
    src = tmp_path / "train"
    src.mkdir()
    ck = {"model": {"flow_lm.out_eos.weight": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                    "flow_lm.out_eos.bias": torch.tensor([0.0])},
          "ema": {"model.flow_lm.out_eos.weight": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                  "model.flow_lm.out_eos.bias": torch.tensor([0.0])},
          "optimizer": {}, "step": 500}
    ckpt = src / "checkpoint_000500.pt"
    torch.save(ck, str(ckpt))
    dump = _make_dump_timed(tmp_path, "s11r", specs, sha=er.sha256_streamed(ckpt))
    items_p = tmp_path / "items.jsonl"
    rows = []
    for s in specs:
        rows.append({"id": f"upb_true_cfg2|{s['filename']}|11", "split": s["split"],
                     "language": "fr", "speaker": s["speaker"], "group": "head_silenced_dump",
                     "censored_at": None, "end_min": 0.8, "end_max": 0.88, "reject": None})
    items_p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (src / "config.json").write_text("{}", encoding="utf-8")
    (src / "checkpoint_000500.json").write_text("{}", encoding="utf-8")
    work = tmp_path / "pipe"
    proc = _run_cli(["pipeline", "--dump", str(dump), "--items", str(items_p),
                     "--checkpoint", str(ckpt), "--weights", "ema", "--out-dir", str(work)])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    body = json.loads((work / "pipeline_receipt.json").read_text())
    assert body["diagnose_verdict"] == "EOS_PATHOLOGY"
    assert body["stages"]["validate"]["verdict"] == "PASS"
    assert body["stages"]["export"]["status"] == "COMPLETE"
    exp = json.loads((work / "export" / "receipt.json").read_text())
    assert exp["valid_for"]["covered_languages"] == ["fr"]
    assert exp["valid_for"]["export_stage"] == "CANDIDATE_PENDING_FREE_RUNNING_CONFIRM"
    assert exp["valid_for"]["fit_labelled_languages"] == ["fr"]
    assert (work / "export" / "checkpoint_000500.pt").exists()


# ------------------------------------------------- Neon #6c regressions

def test_validate_proven_harm_fails_below_coverage():
    # 14/28 premature: CP-lower >> 0.02 is proven harm -> FAIL even though n<30
    items = _vitems(28, "late", lambda i: "early" if i < 14 else "good")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["regimes"]["R"]["status"] == "FAIL"
    assert out["regimes"]["R"]["proven_harm_reasons"]
    assert out["verdict"] == "FAIL"
    # parity failure is likewise proven harm at any n
    items2 = _vitems(10, "late", "good")
    out2 = er.evaluate_validate({"R": _vregime(items2, screen_judged=999)})
    assert out2["regimes"]["R"]["status"] == "FAIL"
    assert any("screen" in r for r in out2["regimes"]["R"]["proven_harm_reasons"])


def test_validate_skipped_regime_never_grants_pass():
    small = _vitems(10, "late", "good", start=500)          # uncovered pathological "gain"
    big = _vitems(90, "good", "good", start=0)              # covered healthy only
    out = er.evaluate_validate(
        {"SMALL": _vregime(small), "BIG": _vregime(big, pathological=False)},
        allow_unjudged_regime=True)
    assert out["regimes"]["SMALL"]["status"] == "SKIPPED_ALLOW_UNJUDGED"
    assert out["pooled"]["any_pathological_significant_gain"] is False
    assert out["verdict"] == "INCONCLUSIVE"  # never PASS on a skipped regime's gain


def test_pooled_cp_ceiling_monotone_scan():
    # single constant ceiling: for fixed k, passing at n implies passing at n+1
    for k in range(0, 9):
        prev = False
        for n in range(60, 121):
            cur = er.cp_upper(k, n) <= er.pooled_cp_ceiling(n)
            assert not (prev and not cur), f"non-monotone at k={k} n={n}"
            prev = cur
    assert er.pooled_cp_ceiling(79) == er.pooled_cp_ceiling(80) == 0.08


def test_validate_delta_good_unrounded_floor():
    # n=30 served 29/30 refit 28/30: exact delta -1/30 must meet -max(0.02,1/30)
    def served(i):
        return "good" if i < 29 else "late"
    def refit(i):
        return "good" if i < 28 else "late"
    items = _vitems(30, served, refit)
    out = er.evaluate_validate({"R": _vregime(items, pathological=False)})
    assert out["regimes"]["R"]["checks"]["delta_good_ge_floor"] is True


def test_validate_premature_pathological_requires_significance():
    # 1-item reduction (10 -> 9, McNemar p=0.5) is not a gain
    def served(i):
        return "early" if i < 10 else "good"
    def refit(i):
        return "early" if 1 <= i < 10 else "good"
    items = _vitems(90, served, refit)
    d = _vregime(items)
    d["pathology_kind"] = "premature"
    out = er.evaluate_validate({"R": d})
    assert out["regimes"]["R"]["checks"]["premature_reduced_vs_served"] is False
    # significant reduction (20 -> 2) passes the premature component
    def served2(i):
        return "early" if i < 20 else "good"
    def refit2(i):
        return "early" if i < 2 else "good"
    items2 = _vitems(90, served2, refit2)
    d2 = _vregime(items2)
    d2["pathology_kind"] = "premature"
    out2 = er.evaluate_validate({"R": d2})
    assert out2["regimes"]["R"]["checks"]["premature_reduced_vs_served"] is True


def test_aggregate_clusters_none_filename_keyed_by_id():
    a = {"id": "c|f1|11", "language": "fr", "filename": None, "duration_s": 1.0,
         "served": "late", "refit": "good", "bias": "good"}
    b = {"id": "c|f2|11", "language": "fr", "filename": None, "duration_s": 1.0,
         "served": "late", "refit": "early", "bias": "good"}
    c1 = er.aggregate_clusters([a, b])
    c2 = er.aggregate_clusters([b, a])  # reversed order: same keys by id
    assert [c["key"] for c in c1] == [c["key"] for c in reversed(c2)]
    assert len(c1) == 2  # distinct ids never collapse


def test_diagnose_kind_aligned_with_healthy():
    # late-heavy but never/premature-clean: HEALTHY and kind None (no caps stamp)
    out = er.evaluate_diagnose({"A": {"all": _row(100, late=50, good=50), "labelled_share": 0.9}})
    assert out["verdict"] == "EOS_HEALTHY"
    assert out["regimes"]["A"]["pathology_kind"] is None
    assert out["regimes"]["A"]["healthy"] is True


def test_export_candidate_blocked_by_recorded_hard_reasons(tmp_path):
    pytest.importorskip("torch")
    src, ckpt, _ck, head = _export_fixture(tmp_path)
    src_sha = er.sha256_streamed(ckpt)
    fit_p, val_p, diag_p = _export_receipts(tmp_path, head, src_sha, validate_pass=False)
    _edit_json(val_p, lambda b: b.__setitem__(
        "gates", {"regimes": {"R": {"recorded_hard_reasons_uncovered": ["premature-pathological requires reduction"]}},
                  "pooled": {"hard_fail_reasons": []}}))
    with pytest.raises(ValueError, match="inconclusive_eligible|pass is not True"):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "cand_blocked"),
                      head_path=str(head), weights="ema",
                      fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                      diagnose_receipt_path=str(diag_p), allow_inconclusive_candidate=True)
    # diagnostic override still works and stamps the override stage
    receipt, code = er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "cand_override"),
                                  head_path=str(head), weights="ema",
                                  fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                                  diagnose_receipt_path=str(diag_p), override_validate_fail=True)
    assert code == 0 and receipt["valid_for"]["export_stage"] == er.EXPORT_STAGE_OVERRIDE


def test_export_closed_scope_must_be_subset_of_covered(tmp_path):
    pytest.importorskip("torch")
    src, ckpt, _ck, head = _export_fixture(tmp_path)
    src_sha = er.sha256_streamed(ckpt)
    fit_p, val_p, diag_p = _export_receipts(tmp_path, head, src_sha)
    with pytest.raises(ValueError, match="subset of covered"):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "cs_bad"),
                      head_path=str(head), weights="ema",
                      fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                      diagnose_receipt_path=str(diag_p), closed_language_scope=["de"])


def test_validate_choose_shift_share_path_cli(tmp_path):
    # fit raw labelled share 70/150 = 0.467 (in [0.35, 0.50)): with the old
    # max_unjudged_share=0.50 the pooled shift would silently refuse; with
    # 0.65 it qualifies and the bias comparison is actually reached.
    pytest.importorskip("torch")
    specs = _specs_plan([("late", "fit")] * 70 + [("late", "fit")] * 80 + [("late", "replay")] * 85)
    dump = _make_dump(tmp_path, "s11r", specs)
    items_p = tmp_path / "items.jsonl"
    rows = []
    for idx, s in enumerate(specs):
        rejected = 70 <= idx < 150  # the middle 80 fit items are unlabelled
        rows.append({"id": f"upb_true_cfg2|{s['filename']}|11", "split": s["split"],
                     "language": "fr", "speaker": s["speaker"], "group": "head_silenced_dump",
                     "censored_at": None,
                     "end_min": None if rejected else 1.0, "end_max": None if rejected else 1.08,
                     "reject": "text_never_complete" if rejected else None})
    items_p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    head_orig = _write_head(tmp_path / "head_orig.pt")
    head_refit = _write_head(tmp_path / "head_refit.pt", bias=1.0)
    out = tmp_path / "validate.json"
    proc = _run_cli(["validate", "--dump", str(dump), "--items", str(items_p),
                     "--head-refit", str(head_refit), "--head-orig", str(head_orig),
                     "--regime-pathological", "s11r", "--out", str(out)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["pooled_bias_shift"] == 1.0  # comparison reached despite share < 0.50
    assert body["verdict"] == "USE_BIAS_ONLY"


# ------------------------------------------------- Neon #6c confirm fixes (FIX-FIRST 1-4)

def test_validate_skipped_recorded_never_harm_not_pass_and_export_blocked(tmp_path):
    # B1 construction 1: covering PASS regime + SKIPPED regime whose refit
    # introduces 20% nevers (recorded, not proven harm) must not PASS, and a
    # forged clean-PASS receipt carrying those gates must not export
    pytest.importorskip("torch")
    big = _vitems(90, "late", "good", start=0)
    small = _vitems(10, "good", lambda i: "never" if i < 2 else "good", start=500)
    out = er.evaluate_validate(
        {"BIG": _vregime(big), "SMALL": _vregime(small)}, allow_unjudged_regime=True)
    assert out["regimes"]["BIG"]["status"] == "PASS"
    assert out["regimes"]["SMALL"]["status"] == "SKIPPED_ALLOW_UNJUDGED"
    assert out["regimes"]["SMALL"]["recorded_hard_reasons_uncovered"]
    assert out["regimes"]["SMALL"]["proven_harm_reasons"] == []
    assert any("never" in r for r in out["regimes"]["SMALL"]["recorded_hard_reasons_uncovered"])
    assert out["verdict"] == "INCONCLUSIVE" and not out["pass"]

    src, ckpt, _ck, head = _export_fixture(tmp_path)
    src_sha = er.sha256_streamed(ckpt)
    fit_p, val_p, diag_p = _export_receipts(tmp_path, head, src_sha)  # forged pass=True/verdict=PASS/PROVEN
    _edit_json(val_p, lambda b: b.__setitem__("gates", out))
    with pytest.raises(ValueError, match="not a clean PASS"):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "exp_skipped_recorded"),
                      head_path=str(head), weights="ema",
                      fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                      diagnose_receipt_path=str(diag_p))
    assert not (tmp_path / "exp_skipped_recorded").exists()


def test_validate_premature_point_uncovered_blocks_candidate(tmp_path):
    # B1 construction 2: single uncovered regime, premature point 10% with
    # every other check passing -> recorded regime + pooled reasons, and
    # the inconclusive-candidate export path stays blocked
    pytest.importorskip("torch")
    items = _vitems(10, "late", lambda i: "early" if i == 0 else "good")
    out = er.evaluate_validate({"R": _vregime(items)})
    assert out["regimes"]["R"]["status"] == "INCONCLUSIVE"
    assert out["regimes"]["R"]["checks"]["premature_point_le_0.05"] is False
    assert any("premature point" in r for r in out["regimes"]["R"]["recorded_hard_reasons_uncovered"])
    assert any("pooled premature point" in r for r in out["pooled"]["recorded_hard_reasons"])
    assert out["verdict"] == "INCONCLUSIVE" and not out["pass"]

    src, ckpt, _ck, head = _export_fixture(tmp_path)
    src_sha = er.sha256_streamed(ckpt)
    fit_p, val_p, diag_p = _export_receipts(tmp_path, head, src_sha, validate_pass=False)
    _edit_json(val_p, lambda b: b.__setitem__("gates", out))
    with pytest.raises(ValueError, match="not a clean PASS|inconclusive_eligible"):
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "exp_prem_point"),
                      head_path=str(head), weights="ema",
                      fit_receipt_path=str(fit_p), validate_receipt_path=str(val_p),
                      diagnose_receipt_path=str(diag_p), allow_inconclusive_candidate=True)
    assert not (tmp_path / "exp_prem_point").exists()


def test_validate_pooled_union_includes_fail_regime():
    # pooled honesty: a FAIL regime's clusters stay in the pooled union, so
    # n_unique_judged cannot shrink and its harm reaches pooled reasons
    a = _vitems(90, "late", "good", start=0)
    b = _vitems(40, "late", lambda i: "early" if i < 10 else "good", start=200)
    out = er.evaluate_validate({"PASSREG": _vregime(a), "FAILREG": _vregime(b)})
    assert out["regimes"]["PASSREG"]["status"] == "PASS"
    assert out["regimes"]["FAILREG"]["status"] == "FAIL"
    assert out["pooled"]["n_unique_judged"] == 130
    assert set(out["pooled"]["included_regimes"]) == {"PASSREG", "FAILREG"}
    assert any("pooled premature point" in r for r in out["pooled"]["hard_fail_reasons"])
    assert any("pooled premature point" in r for r in out["pooled"]["recorded_hard_reasons"])
    assert out["verdict"] == "FAIL"


def test_diagnose_cluster_floor_blocks_seed_repetition(tmp_path):
    # 7 unique filenames x 3 seeds = 21 raw judged but only 7 clusters:
    # seed repetition must not earn the judged>=20 diagnose floor
    pytest.importorskip("torch")
    specs, counter = [], [0]

    def speaker_for(split):
        while True:
            spk = f"clspk{counter[0]}"
            counter[0] += 1
            if er._mirror_split_of("fr", spk) == split:
                return spk

    for idx in range(7):
        split = "fit" if idx < 4 else "replay"
        spk = speaker_for(split)
        for seed in (11, 29, 37):
            specs.append({"filename": f"dup{idx}", "language": "fr", "speaker": spk,
                          "ipa": f"txt{idx}-{seed}", "kind": "good", "split": split, "seed": seed})
    dump = _make_dump(tmp_path, "s11r", specs)
    items = _write_items(tmp_path, specs)
    head = _write_head(tmp_path / "head_orig.pt")
    out = tmp_path / "diagnose.json"
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(items),
                     "--head", str(head), "--out", str(out)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["verdict"] == "EOS_INCONCLUSIVE"
    assert body["gates"]["regimes"]["s11r"]["judged"] == 7
    assert body["regimes"]["s11r"]["n_cluster_unique_items"] == 7
    assert body["regimes"]["s11r"]["n_seed_items_evaluated"] == 21


def test_diagnose_headless_never_healthy(tmp_path):
    # standalone diagnose without --head: adequate clean evidence still
    # cannot emit EOS_HEALTHY (pipeline always supplies a head)
    specs = _specs_plan([("good", "fit")] * 12 + [("good", "replay")] * 12)
    dump = _make_dump(tmp_path, "s11r", specs)
    items = _write_items(tmp_path, specs)
    out = tmp_path / "diagnose.json"
    proc = _run_cli(["diagnose", "--dump", str(dump), "--items", str(items), "--out", str(out)])
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["verdict"] == "EOS_INCONCLUSIVE" and body["verdict"] != "EOS_HEALTHY"
    assert body["regimes"]["s11r"]["prove_status"] == "not_proven_no_head"
    assert body["gates"]["regimes"]["s11r"]["judged"] == 24
