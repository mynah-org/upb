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
        "validate": ("--head-refit", "--allow-unjudged-regime", "--out"),
        "export": ("--checkpoint", "--out-dir", "--head-refit", "--weights"),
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

    never_fail = er.evaluate_diagnose({"A": {"all": _row(100, never=2, early=0, good=98)}})
    assert never_fail["verdict"] == "EOS_PATHOLOGY" and not never_fail["healthy"]

    early_fail = er.evaluate_diagnose({"A": {"all": _row(100, never=0, early=3, good=97)}})
    assert early_fail["verdict"] == "EOS_PATHOLOGY"

    mixed = er.evaluate_diagnose({
        "A": {"all": _row(100, never=0, early=0, good=100)},
        "B": {"all": _row(100, never=5, early=0, good=95)}})
    assert mixed["verdict"] == "EOS_PATHOLOGY"  # every regime must pass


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


# ------------------------------------------------------------------ gates: validate

def _screen(refit, served, bias=None, chosen=None):
    cands = {"served": {"replay": {"all": served}, "fit": {"all": served}},
             "refit": {"replay": {"all": refit}, "fit": {"all": refit}}}
    if bias is not None:
        cands["bias_only"] = {"replay": {"all": bias}, "fit": {"all": bias}}
    return {"candidates": cands, "bias_selection": {"chosen": chosen}}


REFIT_OK = _row(30, good=27, early=0, never=0, late=3)
SERVED_OK = _row(30, good=15, late=15)
BIAS_OK = _row(30, good=20, late=10)


def test_evaluate_validate_pass_and_bias_gate():
    out = er.evaluate_validate({"R": _screen(REFIT_OK, SERVED_OK, BIAS_OK, chosen=1.0)})
    assert out["verdict"] == "PASS" and out["pass"]
    assert out["regimes"]["R"]["checks"]["beats_bias_only"] is True

    bias_better = er.evaluate_validate(
        {"R": _screen(REFIT_OK, SERVED_OK, _row(30, good=28, late=2), chosen=1.0)})
    assert bias_better["verdict"] == "FAIL" and not bias_better["pass"]
    assert bias_better["recommendation"] == "BIAS_ONLY_AT_LEAST_AS_GOOD_AS_REFIT"

    no_bias = er.evaluate_validate({"R": _screen(REFIT_OK, SERVED_OK)})  # chosen None
    assert no_bias["verdict"] == "PASS"
    assert no_bias["regimes"]["R"]["bias_gate"] == "NOT_APPLICABLE_NO_QUALIFYING_SHIFT"


def test_evaluate_validate_each_failure_mode():
    good_not_improved = er.evaluate_validate({"R": _screen(_row(30, good=15, late=15), SERVED_OK)})
    assert good_not_improved["verdict"] == "FAIL"
    assert "good_rate" in " ".join(good_not_improved["regimes"]["R"]["reasons"])

    early = er.evaluate_validate({"R": _screen(_row(100, good=96, early=3, late=1), _row(100, good=50, late=50))})
    assert early["verdict"] == "FAIL" and any("early_rate" in r for r in early["regimes"]["R"]["reasons"])

    never = er.evaluate_validate({"R": _screen(_row(30, good=26, never=1, late=3), SERVED_OK)})
    assert never["verdict"] == "FAIL" and any("never" in r for r in never["regimes"]["R"]["reasons"])


def test_evaluate_validate_unjudged_regimes():
    small = _screen(_row(5, good=5), _row(5, late=5))
    out = er.evaluate_validate({"R": small})
    assert out["verdict"] in ("INCONCLUSIVE", "FAIL") and not out["pass"]
    assert out["regimes"]["R"]["status"] == "INCONCLUSIVE"

    mixed = er.evaluate_validate({"R": small, "S": _screen(REFIT_OK, SERVED_OK)},
                                 allow_unjudged_regime=True)
    assert mixed["verdict"] == "PASS"
    assert mixed["regimes"]["R"]["status"] == "SKIPPED_ALLOW_UNJUDGED"

    all_skipped = er.evaluate_validate({"R": small}, allow_unjudged_regime=True)
    assert all_skipped["verdict"] == "INCONCLUSIVE" and not all_skipped["pass"]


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
    specs = [_spec(i) for i in range(10)]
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
    reg = body["regimes"]["s11r"]
    assert reg["prove_status"] == "PROVEN" and reg["prove_max_abs_diff"] <= er.PROVE_TOLERANCE
    assert reg["table"]["all"]["judged"] == 10 and reg["table"]["all"]["good"] == 10
    assert body["items_filter"]["n_after"] == 10


def test_diagnose_pathology_cli(tmp_path):
    pytest.importorskip("torch")
    specs = [_spec(i) for i in range(8)] + [_spec(8, kind="never"), _spec(9, kind="never")]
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


def test_diagnose_wrong_head_is_integrity_failure(tmp_path):
    pytest.importorskip("torch")
    specs = [_spec(i) for i in range(4)]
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
    specs = [_spec(i) for i in range(10)]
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


# --------------------------------------------------------- end-to-end validate

def test_validate_pass_cli(tmp_path):
    pytest.importorskip("torch")
    specs = []
    for i in range(44):
        split = "fit" if i < 22 else "replay"
        s = _spec(i, kind="late")
        s["split"] = split
        specs.append(s)
    dump = _make_dump(tmp_path, "s11r", specs)
    items_p = tmp_path / "items.jsonl"
    items_p.write_text("".join(json.dumps(r) + "\n" for r in _items(specs)), encoding="utf-8")
    head_orig = _write_head(tmp_path / "head_orig.pt")
    head_refit = _write_head(tmp_path / "head_refit.pt", bias=1.0)  # fires at frame 13: good
    out = tmp_path / "validate.json"
    proc = _run_cli(["validate", "--dump", str(dump), "--items", str(items_p),
                     "--head-refit", str(head_refit), "--head-orig", str(head_orig),
                     "--out", str(out)])
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    body = json.loads(out.read_text())
    assert body["verdict"] == "PASS" and body["pass"]
    cand = body["regimes"]["s11r"]["screen"]["candidates"]
    assert cand["refit"]["replay"]["all"]["good"] == 22
    assert cand["served"]["replay"]["all"]["late"] == 22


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

def test_export_derives_checkpoint_and_proves(tmp_path):
    torch = pytest.importorskip("torch")
    src = tmp_path / "train"
    src.mkdir()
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
    src_sha = er.sha256_streamed(ckpt)
    out_dir = tmp_path / "derived"

    receipt, code = er.run_export(source_dir=str(src), step=500, out_dir=str(out_dir),
                                  head_path=str(head), weights="ema", cfg=2.0)
    assert code == 0 and receipt["status"] == "COMPLETE"
    derived = torch.load(str(out_dir / "checkpoint_000500.pt"), map_location="cpu", weights_only=False)
    assert derived["ema"]["model.flow_lm.out_eos.weight"].tolist() == [[1.0, 3.0]]  # replaced (ema set)
    assert derived["ema"]["model.flow_lm.out_eos.bias"].tolist() == [1.5]
    assert derived["model"]["flow_lm.out_eos.weight"].tolist() == [[1.0, 2.0]]      # raw set untouched
    assert torch.equal(derived["optimizer"]["state"], ck["optimizer"]["state"])     # optimizer carried
    assert torch.equal(derived["ema"]["model.other"], ck["ema"]["model.other"])
    assert er.sha256_streamed(ckpt) == src_sha                                      # source never overwritten
    assert receipt["valid_for"] == {"checkpoint_sha256": src_sha, "weights": "ema", "cfg": 2.0,
                                    "never_a_training_parent": True}
    assert receipt["lineage"]["parent"]["sha256"] == src_sha
    deriv = json.loads((out_dir / "derivation.json").read_text())
    assert deriv["status"] == "COMPLETE" and deriv["n_differences"] == 0
    assert (out_dir / "config.json").exists()
    exp_receipt = json.loads((out_dir / "receipt.json").read_text())
    assert exp_receipt["schema"] == er.SCHEMA_EXPORT and exp_receipt["tool_sha256"]

    with pytest.raises(FileExistsError):  # refuse overwrite
        er.run_export(source_dir=str(src), step=500, out_dir=str(out_dir),
                      head_path=str(head), weights="ema", cfg=2.0)
    with pytest.raises(ValueError):  # cfg is required for valid_for
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "d2"),
                      head_path=str(head), weights="ema")
    with pytest.raises(ValueError):  # expected sha mismatch refuses before writing
        er.run_export(source_dir=str(src), step=500, out_dir=str(tmp_path / "d3"),
                      head_path=str(head), weights="ema", cfg=2.0, checkpoint_sha256="0" * 64)
    assert not (tmp_path / "d2").exists() and not (tmp_path / "d3").exists()
