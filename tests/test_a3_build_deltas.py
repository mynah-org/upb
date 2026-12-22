"""Tests for the offline A3 Delta builder (experiments/prosody/a3_build_deltas.py).

Synthetic fixtures are schema-faithful activation_capture pair captures with
--prefill-capture extras: ``<layer>_prefill@t0.00__<cond>`` matrices with
offset+n_segments+1 rows, ``prefill_offset__<cond>``, ``segments__<cond>``,
``tokens_hash`` (activation_capture.tokens_hash payload over ipa.split()).
Oracles are hand-computed from fixture constants (distinct offsets per
condition, identifiable row values), never from builder internals.

Run: python3 -m pytest -q tests/test_a3_build_deltas.py tests/test_a3_steering.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody import a3_build_deltas as bd
from experiments.prosody import a3_steering as a3
from experiments.prosody import activation_capture as ac
from experiments.prosody import activation_patching as ap

DIM = 4
NSEG = 7
DIFF = 3
OFF = {"host": 5, "mod": 7}          # distinct offsets: extraction must use each condition's own
OFF_WRONG = 3
COND_CODE = {"host": 1000, "mod": 2000, "wrong": 3000}
BASES = ["pairA", "pairB", "pairC"]


def _segs(kind, diff=DIFF):
    segs = ["t", "a", "k", "a", "s", "a", "m"]
    segs[diff] = "a"                  # host base at the diff (polarity holds; suffix may still refuse)
    if kind == "mod":
        segs[diff] = "a\u0303"       # a + combining tilde (nasalized)
    elif kind == "wrong":
        segs[diff] = "a\u02d0"       # a + length mark (wrong modifier)
    return segs


def _value(pair_idx, cond, row, col):
    return float(pair_idx * 100000 + COND_CODE[cond] + row * 10 + col)


def _matrix(pair_idx, cond, nrows):
    return np.array([[_value(pair_idx, cond, r, c) for c in range(DIM)]
                     for r in range(nrows)], dtype=np.float32)


def _tokens(host_words, mod_words):
    payload = "\n".join(host_words) + "\n--mod--\n" + "\n".join(mod_words)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _panel_rows(base):
    return [
        {"filename": f"{base}__base", "ipa": "ta ka sa ma", "language": "pt",
         "speaker": "s1", "audio": f"/d/{base}.wav", "prompt_audio": "/d/p.wav"},
        {"filename": f"{base}__replace_nasal", "ipa": "ta k\u0303a sa ma", "language": "pt",
         "speaker": "s1", "audio": f"/d/{base}.wav", "prompt_audio": "/d/p.wav"},
    ]


def _write_pair_capture(capdir, base, pair_idx, layers=(12,), diff=DIFF):
    capdir.mkdir(parents=True, exist_ok=True)
    payload = {}
    for L in layers:
        for cond in ("host", "mod"):
            payload[f"transformer.layers.{L}_prefill@t0.00__{cond}"] = _matrix(
                pair_idx, cond, OFF[cond] + NSEG + 1)
    payload["prefill_offset__host"] = np.asarray(OFF["host"], dtype=np.int64)
    payload["prefill_offset__mod"] = np.asarray(OFF["mod"], dtype=np.int64)
    payload["segments__host"] = np.asarray(_segs("host", diff))
    payload["segments__mod"] = np.asarray(_segs("mod", diff))
    payload["tokens_hash"] = np.asarray(_tokens(["ta", "ka", "sa", "ma"],
                                                 ["ta", "k\u0303a", "sa", "ma"]))
    path = capdir / f"{base}__capture.npz"
    np.savez(path, **payload)
    return path


def _write_wrongmod(wdir, base, pair_idx, layers=(12,)):
    wdir.mkdir(parents=True, exist_ok=True)
    payload = {}
    for L in layers:
        payload[f"transformer.layers.{L}_prefill@t0.00__host"] = _matrix(
            pair_idx, "host", OFF_WRONG + NSEG + 1)
        payload[f"transformer.layers.{L}_prefill@t0.00__mod"] = _matrix(
            pair_idx, "wrong", OFF_WRONG + NSEG + 1)
    payload["prefill_offset__host"] = np.asarray(OFF_WRONG, dtype=np.int64)
    payload["prefill_offset__mod"] = np.asarray(OFF_WRONG, dtype=np.int64)
    payload["segments__host"] = np.asarray(_segs("host"))
    payload["segments__mod"] = np.asarray(_segs("wrong"))
    payload["tokens_hash"] = np.asarray(_tokens(["ta", "ka", "sa", "ma"],
                                                 ["ta", "ka\u02d0", "sa", "ma"]))
    path = wdir / f"{base}__wrongmod__capture.npz"
    np.savez(path, **payload)
    return path


def _world(tmp_path, bases=BASES, layers=(12,), wrong_layers=(12,), diffs=None):
    capdir, wdir = tmp_path / "caps", tmp_path / "wrong"
    rows = []
    for i, base in enumerate(bases):
        rows += _panel_rows(base)
        d = (diffs or {}).get(base, DIFF)
        _write_pair_capture(capdir, base, i, layers=layers, diff=d)
        _write_wrongmod(wdir, base, i, layers=wrong_layers)
    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                     encoding="utf-8")
    return panel, capdir, wdir


def _run(tmp_path, panel, capdir, wrong_arg, out_name="out", layers=None, k=1):
    argv = ["--panel", str(panel), "--captures-root", str(capdir),
            "--wrongmod-captures", str(wrong_arg), "--out-dir", str(tmp_path / out_name),
            "--k", str(k)]
    for L in (layers or ["12"]):
        argv += ["--layers", str(L)]
    rc = bd.main(argv)
    receipt = json.loads((tmp_path / out_name / "build_receipt.json").read_text(encoding="utf-8"))
    return rc, tmp_path / out_name, receipt


def _anchor(pair_idx, cond):
    off = OFF_WRONG if cond == "wrong" else OFF[cond]
    row = off + (DIFF + 1)           # k=1: first segment after the diff
    return np.array([_value(pair_idx, cond, row, c) for c in range(DIM)])


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_correct_extraction_loo_and_hashes(tmp_path):
    panel, capdir, wdir = _world(tmp_path)
    rc, out, receipt = _run(tmp_path, panel, capdir, wdir)
    assert rc == 0
    assert receipt["below_floor"] is True                 # 3 pairs < design floor 12
    assert receipt["estimator_universe"] == BASES
    assert receipt["panel"]["sha256"] == _sha(panel)
    listing = {e["name"]: e["sha256"] for e in receipt["captures_root"]["listing"]}
    for b in BASES:
        assert listing[f"{b}__capture.npz"] == _sha(capdir / f"{b}__capture.npz")
    # per-pair absolute rows recorded: offset + segment position, per condition
    rec_a = next(r for r in receipt["pairs"] if r["pair_id"] == "pairA")
    assert rec_a["positions"] == {"host_seg": [4], "mod_seg": [4], "wrong_seg": [4]}
    assert rec_a["layers"]["12"]["host"]["abs_rows"] == [5 + 4]
    assert rec_a["layers"]["12"]["mod"]["abs_rows"] == [7 + 4]
    assert rec_a["layers"]["12"]["wrong_abs_rows"] == [3 + 4]
    assert receipt["layers"]["12"]["form"] == "full"
    # hand oracle for held-out pairA: estimators B(1), C(2)
    exp_tgt = np.mean([_anchor(1, "mod") - _anchor(1, "host"),
                       _anchor(2, "mod") - _anchor(2, "host")], axis=0)
    exp_wrong = np.mean([_anchor(1, "wrong") - _anchor(1, "host"),
                         _anchor(2, "wrong") - _anchor(2, "host")], axis=0)
    exp_zs = np.mean([_anchor(1, "mod") - _anchor(1, "wrong"),
                      _anchor(2, "mod") - _anchor(2, "wrong")], axis=0)
    assert (exp_tgt == [1020.0] * DIM).all() and (exp_wrong == [1980.0] * DIM).all()
    assert (exp_zs == [-960.0] * DIM).all()
    for held in BASES:
        fpath = out / f"delta_{held}_L12.npz"
        assert fpath.is_file()
        vectors, prov = a3.read_delta_file(fpath)
        assert set(vectors) == {"tgt", "wrong", "zs"}
        assert np.allclose(vectors["tgt"], exp_tgt)       # same by symmetry of fixtures
        assert np.allclose(vectors["wrong"], exp_wrong)
        assert np.allclose(vectors["zs"], exp_zs)
        assert prov["held_out_pair_id"] == held
        assert prov["estimator_pair_ids"] == sorted(b for b in BASES if b != held)
        assert held not in prov["capture_hashes"]
        for est in prov["estimator_pair_ids"]:
            assert prov["capture_hashes"][est] == _sha(capdir / f"{est}__capture.npz")
        assert prov["layer"] == "transformer.layers.12" and prov["k"] == 1
        # runner contract: the patching verifier accepts the builder output
        ap.validate_delta_capture(ap.load_delta_file(fpath), held_out_pair_id=held,
                                  layer="transformer.layers.12", coordinate_system="symbol",
                                  vectors=["tgt", "wrong", "zs"], k=1)


def test_loo_exclusion_mutating_held_out_changes_nothing(tmp_path):
    panel, capdir, wdir = _world(tmp_path)
    rc1, out1, _ = _run(tmp_path, panel, capdir, wdir, out_name="out1")
    assert rc1 == 0
    before_a, _ = a3.read_delta_file(out1 / "delta_pairA_L12.npz")
    before_b, _ = a3.read_delta_file(out1 / "delta_pairB_L12.npz")
    path = capdir / "pairA__capture.npz"
    with np.load(path) as z:
        data = {k: np.array(z[k]) for k in z.files}
    data["transformer.layers.12_prefill@t0.00__mod"] = (
        data["transformer.layers.12_prefill@t0.00__mod"].copy())
    data["transformer.layers.12_prefill@t0.00__mod"][OFF["mod"] + DIFF + 1] += 777.0
    np.savez(path, **data)
    rc2, out2, _ = _run(tmp_path, panel, capdir, wdir, out_name="out2")
    assert rc2 == 0
    after_a, _ = a3.read_delta_file(out2 / "delta_pairA_L12.npz")
    after_b, _ = a3.read_delta_file(out2 / "delta_pairB_L12.npz")
    assert np.array_equal(before_a["tgt"], after_a["tgt"])      # held-out never estimated from
    assert not np.allclose(before_b["tgt"], after_b["tgt"])     # pairA is an estimator for pairB


def test_missing_capture_refusal(tmp_path):
    panel, capdir, wdir = _world(tmp_path)
    (capdir / "pairB__capture.npz").unlink()
    rc, out, receipt = _run(tmp_path, panel, capdir, wdir)
    assert rc != 0
    assert receipt["estimator_universe"] == ["pairA", "pairC"]
    assert not (out / "delta_pairB_L12.npz").exists()
    assert (out / "delta_pairA_L12.npz").is_file()
    _, prov = a3.read_delta_file(out / "delta_pairA_L12.npz")
    assert prov["estimator_pair_ids"] == ["pairC"]
    kinds = {(r["pair_id"], r["kind"]) for r in receipt["refusals"]}
    assert ("pairB", "missing_capture") in kinds
    rec_b = next(r for r in receipt["pairs"] if r["pair_id"] == "pairB")
    assert rec_b["qualification"]["qualified"] is False
    assert rec_b["qualification"]["reasons"]
    assert receipt["counts"]["excluded"] >= 1


def test_qualification_exclusion_counted(tmp_path):
    # pairBad differs at the LAST segment: no suffix row exists (suffix >= 1 fails)
    panel, capdir, wdir = _world(tmp_path, bases=BASES + ["pairBad"],
                                  diffs={"pairBad": NSEG - 1})
    rc, out, receipt = _run(tmp_path, panel, capdir, wdir)
    assert rc != 0
    assert receipt["estimator_universe"] == BASES
    assert not (out / "delta_pairBad_L12.npz").exists()
    rec = next(r for r in receipt["pairs"] if r["pair_id"] == "pairBad")
    assert rec["verdict"] == "SUBSTITUTION_SPAN" and rec["diff_index"] == NSEG - 1
    assert any("suffix" in r.lower() for r in rec["qualification"]["reasons"])
    assert receipt["counts"]["panel_pairs"] == 4 and receipt["counts"]["qualified"] == 3
    assert receipt["counts"]["excluded"] >= 1
    for b in BASES:
        assert (out / f"delta_{b}_L12.npz").is_file()


def test_tgt_only_layer_without_wrong_captures(tmp_path):
    panel, capdir, wdir = _world(tmp_path, layers=(0, 12), wrong_layers=(12,))
    rc, out, receipt = _run(tmp_path, panel, capdir, wdir, layers=["0,12"])
    assert rc == 0
    assert receipt["layers"]["0"]["form"] == "tgt_only"
    assert receipt["layers"]["12"]["form"] == "full"
    for held in BASES:
        v0, p0 = a3.read_delta_file(out / f"delta_{held}_L0.npz")
        assert set(v0) == {"tgt"} and p0["layer"] == "transformer.layers.0"
        v12, _ = a3.read_delta_file(out / f"delta_{held}_L12.npz")
        assert set(v12) == {"tgt", "wrong", "zs"}


def test_a2_mode_segment_final_positions_and_values(tmp_path):
    # sec.68: --mode A2 anchors at the differing segment itself (DIFF),
    # not the first segment after it (DIFF+1); A1 default unchanged.
    panel, capdir, wdir = _world(tmp_path)
    argv = ["--panel", str(panel), "--captures-root", str(capdir),
            "--wrongmod-captures", str(wdir), "--out-dir",
            str(tmp_path / "outA2"), "--k", "1", "--layers", "12",
            "--mode", "A2"]
    rc = bd.main(argv)
    assert rc == 0
    receipt = json.loads((tmp_path / "outA2" / "build_receipt.json").read_text(encoding="utf-8"))
    assert receipt["params"]["mode"] == "A2"
    rec_a = next(r for r in receipt["pairs"] if r["pair_id"] == "pairA")
    assert rec_a["positions"] == {"host_seg": [DIFF], "mod_seg": [DIFF],
                                  "wrong_seg": [DIFF]}
    assert rec_a["layers"]["12"]["host"]["abs_rows"] == [OFF["host"] + DIFF]
    assert rec_a["layers"]["12"]["mod"]["abs_rows"] == [OFF["mod"] + DIFF]
    assert rec_a["layers"]["12"]["wrong_abs_rows"] == [OFF_WRONG + DIFF]

    def anchor_a2(pair_idx, cond):
        off = OFF_WRONG if cond == "wrong" else OFF[cond]
        row = off + DIFF
        return np.array([_value(pair_idx, cond, row, c) for c in range(DIM)])

    exp_tgt = np.mean([anchor_a2(1, "mod") - anchor_a2(1, "host"),
                       anchor_a2(2, "mod") - anchor_a2(2, "host")], axis=0)
    exp_wrong = np.mean([anchor_a2(1, "wrong") - anchor_a2(1, "host"),
                         anchor_a2(2, "wrong") - anchor_a2(2, "host")], axis=0)
    exp_zs = np.mean([anchor_a2(1, "mod") - anchor_a2(1, "wrong"),
                      anchor_a2(2, "mod") - anchor_a2(2, "wrong")], axis=0)
    vectors, prov = a3.read_delta_file(tmp_path / "outA2" / "delta_pairA_L12.npz")
    assert np.allclose(vectors["tgt"], exp_tgt)
    assert np.allclose(vectors["wrong"], exp_wrong)
    assert np.allclose(vectors["zs"], exp_zs)
    assert prov["held_out_pair_id"] == "pairA" and prov["k"] == 1
    # fixture values are row-linear, so A1/A2 tgt values coincide numerically;
    # the modes are distinguished by the anchored rows asserted above
    # A1 default build records mode A1 and keeps DIFF+1 positions
    rc1, out1, receipt1 = _run(tmp_path, panel, capdir, wdir, out_name="outA1")
    assert rc1 == 0 and receipt1["params"]["mode"] == "A1"
    rec1 = next(r for r in receipt1["pairs"] if r["pair_id"] == "pairA")
    assert rec1["positions"]["host_seg"] == [DIFF + 1]


def test_wrongmod_manifest_form(tmp_path):
    panel, capdir, wdir = _world(tmp_path)
    manifest = wdir / "wrongmod_manifest.json"
    manifest.write_text(json.dumps({"built": [
        {"base": b, "synth_base": f"{b}__wrongmod", "rule": "fixture"} for b in BASES],
        "skipped": []}) + "\n", encoding="utf-8")
    rc, out, receipt = _run(tmp_path, panel, capdir, manifest)
    assert rc == 0
    assert receipt["wrongmod"]["info"]["form"] == "manifest"
    assert receipt["wrongmod"]["info"]["manifest_sha256"] == _sha(manifest)
    assert receipt["layers"]["12"]["form"] == "full"
    assert (out / "delta_pairA_L12.npz").is_file()
