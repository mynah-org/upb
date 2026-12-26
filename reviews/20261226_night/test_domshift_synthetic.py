#!/usr/bin/env python3
"""Synthetic tests for domshift_analysis.py (numpy only, tiny fake cells).

Cases:
  T1 planted affine shift: GENflow latents = base*scale+shift (per-dim);
     GENmimi = RT-like base. Frozen RT head: GENmimi recovered, diagonal
     renorm (S4b, train-only) recovers GENflow, mean-shift (S4a) leaves
     AUC unchanged (invariance). S0/S2/S6 sections present and sane.
  T2 replica gates: refs harvested from a clean first run pass (PASS);
     corrupting RT sidecar labels makes RT->RT diverge -> STOP, exit 3.
  T3 integrity: tampered embedded filename in an RT npz -> FAIL, exit 2.
  T4 unit: GEN tiling/erosion mirrors m3_gap.py on a hand example;
     windows() edge behaviour.

Run: python3 reviews/20261226_night/test_domshift_synthetic.py
(or: python3 -m pytest -q reviews/20261226_night/test_domshift_synthetic.py)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import domshift_analysis as ds  # noqa: E402

TOOL = Path(__file__).resolve().parent / "domshift_analysis.py"
LDIM, T, NPH = 32, 40, 10
TOK = {"VOW": "a", "VOWNAS": "ã", "STOP": "t", "FRIC": "s", "NAS": "m", "LIQ": "l"}
PATTERN = ["VOW", "STOP", "FRIC", "VOW", "NAS",
           "VOWNAS", "LIQ", "VOW", "STOP", "FRIC"]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def eroded_labels(classes):
    """Phone runs of 4 codec frames, 1-frame erosion at both edges."""
    lab = np.full(T, "OTHER", dtype=object)
    for k, c in enumerate(classes):
        lab[4 * k + 1:4 * k + 3] = c
    return lab


def build_cells(root):
    rng = np.random.default_rng(42)
    root = Path(root)
    (root / "rt").mkdir(parents=True)
    (root / "gen" / "probe").mkdir(parents=True)
    (root / "mimi").mkdir(parents=True)
    class_mean = {c: rng.normal(0, 0.3, LDIM) for c in TOK}
    scale = np.exp(rng.uniform(np.log(0.15), np.log(4.0), LDIM))
    shift = rng.normal(0, 2.5, LDIM)

    def base_z(classes, spk_off):
        z = np.empty((T, LDIM), dtype=np.float32)
        for k, c in enumerate(classes):
            for t in range(4 * k, 4 * k + 4):
                z[t] = class_mean[c] + spk_off + rng.normal(0, 1.0, LDIM)
        return z

    def classes_for(i):
        return PATTERN[i % len(PATTERN):] + PATTERN[:i % len(PATTERN)]

    # ---- RT cell: 8 speakers x 3 items
    rt_traces, rt_man, X_all, y_all, spk_all, meta = [], [], [], [], [], []
    cursor = 0
    rt_bases = {}
    i = 0
    for s in range(8):
        off = rng.normal(0, 0.3, LDIM)
        for j in range(3):
            fn = "rt_%03d" % i
            cls = classes_for(i)
            z = base_z(cls, off)
            rt_bases[fn] = z
            np.savez(root / "rt" / ("item_%05d.npz" % i),
                     Z_rt=z.astype(np.float16),
                     filename=np.array([fn]))
            rt_traces.append({"filename": fn})
            rt_man.append({"filename": fn, "speaker": "rt_spk%d" % s,
                           "ipa": "x", "audio": "/fake/%s.wav" % fn})
            lab = eroded_labels(cls)
            X_all.append(ds.windows(z))
            y_all.append(lab)
            spk_all.extend(["rt_spk%d" % s] * T)
            meta.append((cursor, cursor + T, fn, [TOK[c] for c in cls]))
            cursor += T
            i += 1
    write_jsonl(root / "rt_traces.jsonl", rt_traces)
    write_jsonl(root / "rt_manifest.jsonl", rt_man)
    sidecar = root / "m3_phone_v1_labels.npz"
    np.savez(sidecar, X=np.concatenate(X_all).astype(np.float32),
             y=np.concatenate(y_all), spk=np.array(spk_all),
             item_meta=np.array(meta, dtype=object))

    # ---- GEN cells: 8 speakers x 3 items (flow stream0 affine-shifted,
    # stream1 pure noise; mimi RT-like)
    gen_traces, gen_man, oracle_rows, tok_cache = [], [], [], {}
    gen_bases = {}
    i = 0
    for s in range(8):
        off = rng.normal(0, 0.3, LDIM)
        for j in range(3):
            fn = "gen_%03d" % i
            cls = classes_for(i + 3)
            z = base_z(cls, off)
            gen_bases[fn] = z
            z0 = (z * scale + shift).astype(np.float32)
            z1 = rng.normal(0, 1.0, (T, LDIM)).astype(np.float32)
            Z = np.stack([z0, z1], axis=1)
            np.savez(root / "gen" / "probe" / ("item_%05d.npz" % i), Z=Z)
            zm = (z + rng.normal(0, 0.3, (T, LDIM))).astype(np.float32)
            np.savez(root / "mimi" / ("item_%05d.npz" % i),
                     Z_rt=zm.astype(np.float16), filename=np.array([fn]))
            gen_traces.append({"filename": fn})
            gen_man.append({"filename": fn, "speaker": "gen_spk%d" % s,
                            "ipa": "x"})
            ends = {str(k): (k + 1) * 16 - 1 for k in range(NPH)}
            oracle_rows.append({"filename": fn, "nat_align": {
                "end_frame_by_phone": ends, "reached_idx": NPH - 1,
                "n_phones": NPH}})
            tok_cache[fn] = [TOK[c] for c in cls]
            i += 1
    write_jsonl(root / "gen_traces.jsonl", gen_traces)
    write_jsonl(root / "gen_manifest.jsonl", gen_man)
    (root / "oracle_v1.json").write_text(
        json.dumps({"schema": "upb-eos-oracle/1", "rows": oracle_rows}))
    (root / "token_cache.json").write_text(json.dumps(tok_cache))
    paths = {"rt_dir": str(root / "rt"), "rt_traces": str(root / "rt_traces.jsonl"),
             "rt_manifest": str(root / "rt_manifest.jsonl"),
             "sidecar": str(sidecar), "gen_dir": str(root / "gen" / "probe"),
             "gen_traces": str(root / "gen_traces.jsonl"),
             "gen_manifest": str(root / "gen_manifest.jsonl"),
             "oracle": str(root / "oracle_v1.json"),
             "mimi_dir": str(root / "mimi"),
             "tok": str(root / "token_cache.json"), "root": root}
    kept = {"scale": scale, "shift": shift, "gen_bases": gen_bases}
    return paths, kept


def run_cli(paths, out, extra=()):
    cmd = [sys.executable, str(TOOL),
           "--rt-dir", paths["rt_dir"], "--rt-traces", paths["rt_traces"],
           "--rt-manifest", paths["rt_manifest"],
           "--rt-label-sidecar", paths["sidecar"],
           "--gen-flow-dir", paths["gen_dir"],
           "--gen-traces", paths["gen_traces"],
           "--gen-manifest", paths["gen_manifest"],
           "--gen-oracle", paths["oracle"],
           "--gen-mimi-dir", paths["mimi_dir"],
           "--gen-token-cache", paths["tok"],
           "--bootstrap-b", "50", "--seed", "7", "--out", str(out)]
    cmd += list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True)
    doc = json.loads(Path(out).read_text()) if Path(out).exists() else None
    return r.returncode, doc, r.stdout + r.stderr


def cell_mean(cell):
    vals = [v["auc"] for v in cell.values() if v.get("auc") is not None]
    assert vals, "cell has no AUCs"
    return float(np.mean(vals))


def test_tiling_and_windows_units():
    lab = ds.tile_gen_labels(12, {"0": 15, "1": 31, "2": 39}, ["a", "t", "s"])
    exp = np.full(12, "OTHER", dtype=object)
    exp[1:3] = "VOW"; exp[5:7] = "STOP"; exp[8:10] = "FRIC"
    assert lab.tolist() == exp.tolist(), lab.tolist()
    # idx beyond toks: skipped, prev_end not advanced (m3_gap semantics)
    lab2 = ds.tile_gen_labels(16, {"0": 15, "7": 63}, ["a"])
    exp2 = np.full(16, "OTHER", dtype=object)
    exp2[1:3] = "VOW"
    assert lab2.tolist() == exp2.tolist(), lab2.tolist()
    lagged = ds.tile_gen_labels(12, {"0": 15, "1": 31, "2": 39},
                                ["a", "t", "s"], lag=1)
    assert lagged[2] == "VOW" and lagged[1] == "OTHER" and lagged[6] == "STOP"
    z1 = np.zeros((1, LDIM), dtype=np.float32)
    assert ds.windows(z1).shape == (1, 96)
    z3 = np.arange(96, dtype=np.float32).reshape(3, LDIM)
    w = ds.windows(z3)
    assert np.allclose(w[0, :32], z3[0]) and np.allclose(w[0, 32:64], z3[0])
    assert np.allclose(w[0, 64:], z3[1]) and np.allclose(w[2, :32], z3[1])


def test_planted_affine_shift_recovered_by_diag_renorm():
    with tempfile.TemporaryDirectory() as td:
        paths, kept = build_cells(Path(td) / "cells")
        out = Path(td) / "out1.json"
        rc, doc, log = run_cli(paths, out)
        assert rc == 0, log
        assert doc["schema"] == "upb-domshift/1"
        assert doc["status"] == "WARN-NO-REFERENCE"
        assert doc["integrity_S0"]["speaker_overlap_RT_GEN"] == []
        assert doc["integrity_S0"]["RT"]["n_items"] == 24
        assert doc["domain_S2"]["primary"]["frame_auc"] > 0.7, doc["domain_S2"]
        assert doc["domain_S2"]["S2b_within_RT_speaker_heldout"] is not None
        dec = doc["decisive_RT_head"]
        m_rt = cell_mean(dec["frozen_RT_head_on_RT_test"])
        m_flow = cell_mean(dec["frozen_RT_head_on_GENflow"])
        m_mimi = cell_mean(dec["frozen_RT_head_on_GENmimi"])
        assert m_rt >= 0.80, m_rt
        assert m_mimi >= 0.80, m_mimi
        for cell in (dec["frozen_RT_head_on_RT_test"],
                     dec["frozen_RT_head_on_GENflow"],
                     dec["frozen_RT_head_on_GENmimi"]):
            for e in cell.values():
                assert e["ci95_cluster_bootstrap"] is not None
        s4 = doc["alignment_S4"]
        diag_cells = s4["diag"]["cells"]
        key = [k for k in diag_cells if k.startswith("RT_head_on_mapped_GENflow")][0]
        m_diag = cell_mean(diag_cells[key])
        assert m_diag >= 0.85, (m_diag, m_flow)
        assert m_diag >= m_flow + 0.03, (m_diag, m_flow)
        ms_key = [k for k in s4["mean_shift"]["cells"]
                  if k.startswith("RT_head_on_mapped_GENflow")][0]
        m_ms = cell_mean(s4["mean_shift"]["cells"][ms_key])
        assert abs(m_ms - m_flow) < 0.02, (m_ms, m_flow)
        assert s4["skipped_optional"]["CORAL"]
        s6 = doc["controls_S6"]
        assert set(s6["GEN_lag_sweep_RT_head"]["lags"]) == \
            {"lag_-2", "lag_-1", "lag_+1", "lag_+2"}
        assert s6["GEN_other_stream"]["stream"] == 1
        # function-level: train-only diag map inverts the planted affine
        # (mapped z close to the unshifted base, much closer than raw)
        rng = np.random.default_rng(0)
        src_items = [{"z": (b * kept["scale"] + kept["shift"]).astype(np.float32)}
                     for b in list(kept["gen_bases"].values())[:12]]
        tgt_items = [{"z": b} for b in list(kept["gen_bases"].values())[:12]]
        mp = ds.fit_map(src_items, tgt_items, "diag")
        fn0 = list(kept["gen_bases"])[0]
        raw = (kept["gen_bases"][fn0] * kept["scale"] + kept["shift"])
        mapped = ds.apply_map(raw.astype(np.float32), mp).astype(np.float64)
        base = kept["gen_bases"][fn0].astype(np.float64)
        assert np.mean((mapped - base) ** 2) < 0.3 * np.mean((raw - base) ** 2)


def test_replica_gate_passes_then_fires_on_corrupted_labels():
    with tempfile.TemporaryDirectory() as td:
        paths, _ = build_cells(Path(td) / "cells")
        rc, doc, log = run_cli(paths, Path(td) / "o1.json")
        assert rc == 0, log
        def ref_of(cellkey, wrap):
            cell = doc["separability_S3"][cellkey]
            return {wrap: {k: v["auc"] for k, v in cell.items()
                           if v["auc"] is not None}}
        rt_ref = Path(td) / "m3_phone_v1.json"
        gen_ref = Path(td) / "m3_gen_train_v1.json"
        rt_ref.write_text(json.dumps(ref_of("RT->RT", "aucs")))
        gen_ref.write_text(json.dumps(ref_of("GENflow->GENflow",
                                             "aucs_gen_trained")))
        extra = ["--rt-ref-json", str(rt_ref), "--gen-ref-json", str(gen_ref)]
        rc, doc2, log = run_cli(paths, Path(td) / "o2.json", extra)
        assert rc == 0, log
        assert doc2["status"] == "PASS", doc2["status"]
        assert doc2["replica_gates"]["RT_to_RT_vs_m3_phone_v1"]["pass"] is True
        # corrupt RT sidecar labels -> RT->RT must diverge -> STOP
        sc = np.load(paths["sidecar"], allow_pickle=True)
        rng = np.random.default_rng(1)
        sc_y = sc["y"].copy()
        sc_y = sc_y[rng.permutation(len(sc_y))]
        np.savez(paths["sidecar"], X=sc["X"], y=sc_y, spk=sc["spk"],
                 item_meta=sc["item_meta"])
        rc, doc3, log = run_cli(paths, Path(td) / "o3.json", extra)
        assert rc == 3, (rc, log)
        assert doc3["status"] == "STOP-REPLICA-FAIL"
        assert doc3["replica_gates"]["RT_to_RT_vs_m3_phone_v1"]["pass"] is False
        assert doc3["decisive_RT_head"]["skipped"]


def test_integrity_fail_closed_on_filename_mismatch():
    with tempfile.TemporaryDirectory() as td:
        paths, _ = build_cells(Path(td) / "cells")
        p = Path(paths["rt_dir"]) / "item_00003.npz"
        d = np.load(p)
        np.savez(p, Z_rt=d["Z_rt"], filename=np.array(["tampered"]))
        rc, doc, log = run_cli(paths, Path(td) / "o.json")
        assert rc == 2, (rc, log)
        assert doc["status"] == "FAIL-INTEGRITY"
        assert "filename join mismatch" in doc["error"]


if __name__ == "__main__":
    fns = [f for f in sorted(globals()) if f.startswith("test_")]
    failed = 0
    for name in fns:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception as e:
            failed += 1
            print("FAIL", name, repr(e))
    print("done: %d/%d passed" % (len(fns) - failed, len(fns)))
    sys.exit(1 if failed else 0)