#!/usr/bin/env python3
"""Day pack of 2026-12-12 (worker 1): what was read after the night pack — the seed replication of the joint sibilant
holdout (hybrid and flat, three seeds), the second hybrid parent, the relational parents' arms, the matched flat arm
of the joint holdout, and the core-lane holdout (q). Written by RULE from files that exist; nothing is listened to
here. Successes AND failures are selected on purpose (classes below).

Panels and rows (first 3 of each class, by sorted file name; a row with an unread token is left out)
  xz2   held-out zˤ: classes by (hybrid XZS seed 3 marked, flat XZS seed 3 marked)
  sx2   held-out sˤ: the same two arms, pair sˤ|s
  qx2   q: classes by (seen arm marked, held-out arm marked) — the held-out arm mostly FAILS here
A column is added only if its generation finished and its checkpoint index exists; what is left out is printed.
usage: day_20261212.py OUT_DIR"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec_ = importlib.util.spec_from_file_location("night", os.path.join(HERE, "night_20261212.py"))
N = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(N)
R9, G, RUNS, jl, marks, CV = N.R9, N.G, N.RUNS, N.jl, N.marks, N.CV
K = ["cs", "en", "hi", "it", "sw", "xh", "yo", "kab"]
# label: (checkpoint directory, description, evaluation label, panels it was read on)
CAND = {
    "hybrid XZS seed 1": (f"{RUNS}/R10-HYBRID-XZS/train", "hybrid + Kabyle WITHOUT zˤ and sˤ (seed 1)", "HYBRID-XZS", ("xz2", "sx2")),
    "hybrid XZS seed 2": (f"{RUNS}/FROM-PEER/R10-HYBRID-XZS-S2", "hybrid + Kabyle WITHOUT zˤ and sˤ (seed 2)", "HYBRID-XZS-S2", ("xz2", "sx2")),
    "hybrid XZS seed 3": (f"{RUNS}/FROM-PEER/R10-HYBRID-XZS-S3", "hybrid + Kabyle WITHOUT zˤ and sˤ (seed 3)", "HYBRID-XZS-S3", ("xz2", "sx2")),
    "flat XZS seed 1": (f"{RUNS}/R10-FLAT-XZS/train", "flat + Kabyle WITHOUT zˤ and sˤ (seed 1)", "FLAT-XZS", ("xz2", "sx2")),
    "flat XZS seed 2": (f"{RUNS}/FROM-PEER/R10-FLAT-XZS-S2", "flat + Kabyle WITHOUT zˤ and sˤ (seed 2)", "FLAT-XZS-S2", ("xz2", "sx2")),
    "flat XZS seed 3": (f"{RUNS}/FROM-PEER/R10-FLAT-XZS-S3", "flat + Kabyle WITHOUT zˤ and sˤ (seed 3)", "FLAT-XZS-S3", ("xz2", "sx2")),
    "hybrid parent 2, zˤ held out": (f"{RUNS}/R10-HYBP2-XZ/train", "second hybrid parent + Kabyle WITHOUT zˤ", "HYBP2-XZ", ("xz2",)),
    "relational 1, zˤ held out": (f"{RUNS}/FROM-PEER/R10-REL1-XZ", "relational parent (free map) + Kabyle WITHOUT zˤ", "REL1-XZ", ("xz2",)),
    "relational 2, zˤ held out": (f"{RUNS}/FROM-PEER/R10-REL2-XZ", "relational parent (bounded map) + Kabyle WITHOUT zˤ", "REL2-XZ", ("xz2",)),
    "hybrid joint {zˤ, ðˤ} held out": (f"{RUNS}/FROM-PEER/R10-HYBRID-XJ", "hybrid + Kabyle WITHOUT zˤ and ðˤ", "HYBRID-XJ", ("xz2",)),
    "flat joint {zˤ, ðˤ} held out": (f"{RUNS}/FROM-PEER/R10-FLAT-XJ", "flat + Kabyle WITHOUT zˤ and ðˤ", "FLAT-XJ", ("xz2",)),
    "hybrid, q seen": (f"{RUNS}/R10-HYBRID-A4K/train", "hybrid + Kabyle, all segments (q among the donor rows)", "HYBRID-A4K", ("qx2",)),
    "hybrid, q held out": (f"{RUNS}/FROM-PEER/R10-HYBRID-XQ", "hybrid + Kabyle WITHOUT q", "HYBRID-XQ", ("qx2",)),
}
DIR = {"xz2": "XZ2", "sx2": "SX2", "qx2": "QX2"}
PANELS = {"xz2": (f"{R9}/panels/acq_xz/kab_zx2.jsonl", "zˤ", "zˤ|z", "hybrid XZS seed 3", "flat XZS seed 3", "zˤ and sˤ were never in these arms' training rows; the probe judges the MARKING, not the base consonant"),
          "sx2": (f"{R9}/panels/acq_xz/kab_sx2.jsonl", "sˤ", "sˤ|s", "hybrid XZS seed 3", "flat XZS seed 3", "sˤ and zˤ were never in these arms' training rows; the probe judges the MARKING, not the base consonant"),
          "qx2": (f"{G}/runs/PREP/kab_qx2.jsonl", "q", "q|k", "hybrid, q seen", "hybrid, q held out", "q differs from k by PLACE (core lane); with q held out the model mostly does not produce it")}


def main(out):
    os.makedirs(out, exist_ok=True)
    models, columns, left_out = {}, [], []
    for label, (base, what, x, panels) in CAND.items():
        if not os.path.exists(f"{base}/checkpoint_001000.json"):
            left_out.append(f"{label}: no checkpoint index at {base}"); continue
        ro = {p: {"gen": f"{RUNS}/{DIR[p]}/{x}/kab", "probe": f"{RUNS}/{DIR[p]}/{x}"} for p in panels if os.path.exists(f"{RUNS}/{DIR[p]}/{x}/kab/results.json")}
        if not ro:
            left_out.append(f"{label}: no finished generation"); continue
        models[label] = {"checkpoint": f"{base}/checkpoint_001000.pt", "index": f"{base}/checkpoint_001000.json", "weights": "raw", "description": what, "trained_languages": K}
        columns.append({"label": label, "model": label, "description": what, "readouts": ro})
    cases, classes = [], {}
    for p, (rows_p, sym, pair, a_lab, b_lab, note) in PANELS.items():
        if a_lab not in models or b_lab not in models:
            left_out.append(f"panel {p}: a selecting arm is missing"); continue
        rows = {r["filename"]: r for r in jl(rows_p)}
        A = marks(f"{RUNS}/{DIR[p]}/{CAND[a_lab][2]}/kab_tokens.jsonl", sym, pair)
        B = marks(f"{RUNS}/{DIR[p]}/{CAND[b_lab][2]}/kab_tokens.jsonl", sym, pair)
        cl = {f"marked by '{a_lab}' and by '{b_lab}'": [], f"marked only by '{a_lab}'": [], f"marked only by '{b_lab}'": [], "marked by neither": []}
        for fn in sorted(rows):
            if fn in A and fn in B and rows[fn].get("prompt_audio"):
                cl[list(cl)[(0 if B[fn] else 1) if A[fn] else (2 if B[fn] else 3)]].append(fn)
        classes[p] = {k: len(v) for k, v in cl.items()}
        for k, v in cl.items():
            for fn in v[:3]:
                r = rows[fn]
                cases.append({"schema": "upb-lab-case/1", "id": f"kab-{p}-{fn}", "version": 1, "language": "kab", "kind": "contrast", "category": "held_out_segment", "panel": p,
                              "text": r.get("text", ""), "ipa": r["ipa"], "source": {"filename": fn, "audio": r["audio"]},
                              "prompt": {"audio": r["prompt_audio"], **({"ipa": r["prompt_ipa"]} if r.get("prompt_ipa") else {})},
                              "reference": {**CV, "path": r["audio"], "dialect": "Kabyle (Common Voice)", "expected_pronunciation": r["ipa"], "note_fragment": "the target recording may be a cut of a longer sentence"},
                              "target": {"pair": pair, "note": note}, "selection": f"probe class \"{k}\" ({len(v)} rows); first 3 by file name"})
    with open(f"{out}/cases_day_20261212.jsonl", "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    json.dump({"models": models}, open(f"{out}/models_day_20261212.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    spec = {"title": "UPB Listening Laboratory: day pack 2026-12-12 (seed replication of held-out zˤ / sˤ, second parent, relational parents, held-out q)", "seed": 11, "condition": "upb_true_cfg2",
            "note": "Private, local. Rows are selected by stated rules, FAILURES INCLUDED: each panel shows rows where both selecting arms, only one, or neither is judged marked. "
                    "The probe judges the mark at the expected position; whether the base consonant is right is a separate question to listen for. On the q panel the held-out arm is expected to fail.",
            "cases": [f"{out}/cases_day_20261212.jsonl"], "models": f"{out}/models_day_20261212.json", "columns": columns,
            "coverage": [{"language": "Kabyle", "status": "ACQUIRED in the acquisition arms", "phenomena": "pharyngealization of z and s (held out); uvular q (held out)", "note": "the only language in this pack"}]}
    json.dump(spec, open(f"{out}/spec_day_20261212.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"cases": len(cases), "columns": len(columns), "classes": classes, "left_out": left_out}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
