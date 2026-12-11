#!/usr/bin/env python3
"""Night pack of 2026-12-12 (worker 1): the causal interventions on the held-out zˤ arm beside the model's own output,
the joint-holdout arms, and injection on plain z. Written by RULE from files that exist; nothing is listened to here.

Panels
  xz2   held-out zˤ panel. Rows by sorted file name, the first 3 of each class of the calibrated probe on the hybrid
        zˤ-held-out arm (untouched) and the hybrid joint-holdout arm {zˤ, ðˤ}: marked in both; only in the single
        holdout; only in the joint holdout; in neither.
  zt    plain-z twin panel: the first 4 rows by file name where the injected pharyngeal modifier is judged marked,
        and the first 2 where it is not.
Columns
  the standard readouts of the arms, then one column per finished intervention cell (label "intervened: NAME"), each
  bound to the model whose checkpoint the cell read (sha256). A cell whose checkpoint is in no registry entry, or
  that did not finish COMPLETE, is left out and listed in the output.
usage: night_20261212.py OUT_DIR"""
import glob
import json
import os
import sys

R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
G = "/home/gabriele/fable-upb-staging/gap_cycle_20261211"
RUNS, IV = f"{R9}/runs", f"{G}/runs/IV"
CV = {"kind": "evaluation_recording", "dataset": "Mozilla Common Voice", "license": "CC0-1.0", "url": "https://commonvoice.mozilla.org/datasets",
      "attribution": "Common Voice contributors (CC0)"}
PANEL_OF = (("ZT", "zt"), ("ZX", "xz2"))            # by prefix of the cell's group directory; other groups (sˤ) have no cases here


def jl(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def marks(tokens, sym, pair):
    """file name -> every token of `sym` in it judged marked (rows with an unread token are left out)."""
    o, bad = {}, set()
    for t in jl(tokens):
        if t.get("rec") != "token" or t.get("role") == "reference" or t.get("sym") != sym:
            continue
        if t.get("status") != "ok" or pair not in (t.get("scores") or {}):
            bad.add(t["filename"]); continue
        o.setdefault(t["filename"], []).append(t["scores"][pair] > 0)
    return {k: all(v) for k, v in o.items() if k not in bad}


def pick(classes, n):
    return [(fn, k, len(v)) for k, v in classes.items() for fn in v[:n]]


def main(out):
    os.makedirs(out, exist_ok=True)
    K = ["cs", "en", "hi", "it", "sw", "xh", "yo", "kab"]

    def model(base, what):
        return {"checkpoint": f"{base}/checkpoint_001000.pt", "index": f"{base}/checkpoint_001000.json", "weights": "raw", "description": what, "trained_languages": K}
    cand = {"hybrid-heldout": (f"{RUNS}/R10-HYBRID-XZ/train", "hybrid + Kabyle WITHOUT zˤ (seed 1)", "HYBRID-XZ"),
            "hybrid-heldout-s2": (f"{RUNS}/R10-HYBRID-XZ-S2/train", "hybrid + Kabyle WITHOUT zˤ (seed 2)", "HYBRID-XZ-S2"),
            "hybrid-heldout-s3": (f"{RUNS}/R10-HYBRID-XZ-S3/train", "hybrid + Kabyle WITHOUT zˤ (seed 3)", "HYBRID-XZ-S3"),
            "hybrid-seen": (f"{RUNS}/R10-HYBRID-A4K/train", "hybrid + Kabyle, all segments", "HYBRID-A4K"),
            "flat-heldout": (f"{RUNS}/R10-FLAT-XZ/train", "flat + Kabyle WITHOUT zˤ", "FLAT-XZ"),
            "hybrid-joint-heldout": (f"{RUNS}/FROM-PEER/R10-HYBRID-XJ", "hybrid + Kabyle WITHOUT zˤ and ðˤ", "HYBRID-XJ"),
            "flat-joint-heldout": (f"{RUNS}/FROM-PEER/R10-FLAT-XJ", "flat + Kabyle WITHOUT zˤ and ðˤ", "FLAT-XJ")}
    models, columns, left_out = {}, [], []
    for label, (base, what, x) in cand.items():
        if not os.path.exists(f"{base}/checkpoint_001000.json"):
            left_out.append(f"{label}: no checkpoint index at {base}"); continue
        models[label] = model(base, what)
        ro = {"xz2": {"gen": f"{RUNS}/XZ2/{x}/kab", "probe": f"{RUNS}/XZ2/{x}"}} if os.path.exists(f"{RUNS}/XZ2/{x}/kab/results.json") else {}
        if ro and not label.endswith(("-s2", "-s3")):
            columns.append({"label": label, "model": label, "description": what, "readouts": ro})
    by_sha = {json.load(open(m["index"], encoding="utf-8"))["full_sha256"]: k for k, m in models.items()}
    for d in sorted(glob.glob(f"{IV}/*/*/")):
        group, cell = os.path.basename(os.path.dirname(d.rstrip("/"))), os.path.basename(d.rstrip("/"))
        panel = next((p for pre, p in PANEL_OF if group.startswith(pre)), None)
        if group.startswith("_") or panel is None:
            continue
        try:
            rec = json.load(open(f"{d}iv_panel.json", encoding="utf-8"))
        except (OSError, ValueError):
            left_out.append(f"{group}/{cell}: no panel record"); continue
        m = by_sha.get(rec.get("checkpoint_sha256"))
        if rec.get("status") != "COMPLETE" or m is None:
            left_out.append(f"{group}/{cell}: status {rec.get('status')}, model {m}"); continue
        columns.append({"label": f"intervened: {group}/{cell} on {m}", "model": m, "description": f"encoder input edited at inference ({cell}); not a model's output",
                        "readouts": {panel: {"gen": f"{d}kab", "probe": d.rstrip("/"), "intervened": True}}})
    cases = []

    def case(r, panel, pair, note, why):
        return {"schema": "upb-lab-case/1", "id": f"kab-{panel}-{r['filename']}", "version": 1, "language": "kab", "kind": "contrast", "category": "held_out_segment" if panel == "xz2" else "intervention",
                "panel": panel, "text": r.get("text", ""), "ipa": r["ipa"], "source": {"filename": r["filename"], "audio": r["audio"]},
                "prompt": {"audio": r["prompt_audio"], **({"ipa": r["prompt_ipa"]} if r.get("prompt_ipa") else {})},
                "reference": {**CV, "path": r["audio"], "dialect": "Kabyle (Common Voice)", "expected_pronunciation": r["ipa"], "note_fragment": "the target recording may be a cut of a longer sentence"},
                "target": {"pair": pair, "note": note}, "selection": why}
    panel = {r["filename"]: r for r in jl(f"{R9}/panels/acq_xz/kab_zx2.jsonl")}
    H = marks(f"{RUNS}/XZ2/HYBRID-XZ/kab_tokens.jsonl", "zˤ", "zˤ|z")
    J = marks(f"{RUNS}/XZ2/HYBRID-XJ/kab_tokens.jsonl", "zˤ", "zˤ|z") if "hybrid-joint-heldout" in models else {}
    cl = {"marked in the single and in the joint holdout": [], "marked only in the single holdout": [], "marked only in the joint holdout": [], "marked in neither": []}
    for fn in sorted(panel):
        if fn in H and (fn in J or not J):
            a, b = H[fn], J.get(fn, False)
            cl[list(cl)[(0 if b else 1) if a else (2 if b else 3)]].append(fn)
    for fn, k, n in pick(cl, 3):
        cases.append(case(panel[fn], "xz2", "zˤ|z", "zˤ was never in the held-out arms' training rows; the probe judges the MARKING, not the base consonant", f"probe class '{k}' ({n} rows); first 3 by file name"))
    zt = f"{IV}/ZT/z_inject_pharyngeal/kab_tokens.intervened.jsonl"
    if os.path.exists(zt):
        twin = {r["filename"]: r for r in jl(f"{G}/runs/PREP/kab_ztwin.jsonl")}
        I = marks(zt, "z", "zˤ|z")
        c2 = {"injected modifier judged marked": [fn for fn in sorted(twin) if I.get(fn) is True], "injected modifier not judged marked": [fn for fn in sorted(twin) if I.get(fn) is False]}
        for fn, k, n in pick({list(c2)[0]: c2[list(c2)[0]][:4], list(c2)[1]: c2[list(c2)[1]][:2]}, 4):
            if twin[fn].get("prompt_audio"):
                cases.append(case(twin[fn], "zt", "zˤ|z", "the text has a plain z; the pharyngeal modifier is added at inference in the intervened columns", f"'{k}' ({len(c2[k])} rows); first by file name"))
    with open(f"{out}/cases_night_20261212.jsonl", "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    json.dump({"models": models}, open(f"{out}/models_night_20261212.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    spec = {"title": "UPB Listening Laboratory: night pack 2026-12-12 (causal interventions on held-out zˤ, joint holdout, injection on plain z)", "seed": 11, "condition": "upb_true_cfg2",
            "note": "Private, local. Columns labelled 'intervened' are NOT model outputs: the encoder input was edited at inference. Rows are selected by stated rules, failures included. "
                    "The probe judges pharyngeal marking at the expected position; whether the base consonant is still z is a separate question, and the joint-holdout arm is the case to listen for it.",
            "cases": [f"{out}/cases_night_20261212.jsonl"], "models": f"{out}/models_night_20261212.json", "columns": columns,
            "coverage": [{"language": "Kabyle", "status": "ACQUIRED in the acquisition arms", "phenomena": "pharyngealization of z (held out)", "note": "the only language in this pack"}]}
    json.dump(spec, open(f"{out}/spec_night_20261212.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"cases": len(cases), "columns": len(columns), "classes": {k: len(v) for k, v in cl.items()}, "left_out": left_out}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
