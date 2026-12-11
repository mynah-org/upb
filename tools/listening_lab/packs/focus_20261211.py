#!/usr/bin/env python3
"""Focused pack of 2026-12-11 (worker 1): cases, model registry and pack specification, written by RULE from files
that exist (no model output is listened to here; where a rule uses the probe, the rule is stated in the case).

Panels
  kab        14 Kabyle sentences of the campaign's fixed listening rows (5 with q, 5 with ðˤ, 4 with ħ / ʕ), standard readout
  xz2        held-out zˤ panel (replacement panel): by sorted file name, the first 3 rows of each outcome class of the
             calibrated probe on the two held-out arms (hybrid marked / flat not; both marked; neither; flat only)
  preserve   parent languages: per language the first 2 rows in evaluator order, plus the first 2 rows per language
             that reach the frame cap in the hybrid held-out arm (EOS failures shown on purpose)
usage: focus_20261211.py OUT_DIR"""
import hashlib
import json
import os
import sys

R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
RUNS = f"{R9}/runs"
CV = {"kind": "evaluation_recording", "dataset": "Mozilla Common Voice", "license": "CC0-1.0", "url": "https://commonvoice.mozilla.org/datasets",
      "attribution": "Common Voice contributors (CC0)"}
TRAINED = ["cs", "en", "hi", "it", "sw", "xh", "yo"]
h = lambda s: hashlib.sha256(str(s).encode()).hexdigest()   # noqa: E731


def jl(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def ref_of(row, dialect=""):
    src = str(row.get("source") or row.get("filename") or "")
    if "common_voice" in src or "common_voice" in str(row.get("filename")):
        return {**CV, "path": row["audio"], "dialect": dialect, "expected_pronunciation": row["ipa"], "note_fragment": "the target recording may be a cut of a longer sentence"}
    return {"kind": "evaluation_recording", "dataset": src.split("__")[0] or "evaluation set", "license": "see dataset", "path": row["audio"], "expected_pronunciation": row["ipa"]}


def main(out):
    os.makedirs(out, exist_ok=True)
    cases = []
    # --- kab
    man = {r["filename"]: r for r in jl(f"{RUNS}/R10-FLAT-A4K/eval/kab/eval_manifest.jsonl")}
    for r in json.load(open(f"{R9}/listening_packs/kabyle_rows_R10.json", encoding="utf-8")):
        m = man.get(r["filename"])
        if m is None:
            continue
        pair = "q|k" if "q" in r["ipa"] else "zˤ|z" if "zˤ" in r["ipa"] else "ħ|h" if "ħ" in r["ipa"] else None
        cases.append({"schema": "upb-lab-case/1", "id": f"kab-std-{r['filename']}", "version": 1, "language": "kab", "kind": "sentence", "category": "acquired", "panel": "kab",
                      "text": r.get("text", ""), "ipa": r["ipa"], "source": {"filename": r["filename"], "audio": r["audio"]}, "prompt": {"audio": m["prompt_audio"]},
                      "reference": ref_of({**r, "source": "common_voice"}, "Kabyle (Common Voice)"), **({"target": {"pair": pair, "note": "marked member must be realised; plain twin must stay plain"}} if pair else {}),
                      "selection": "campaign listening rows (fixed rule: 5 with q, 5 with ðˤ, 4 with ħ / ʕ, sorted by file name)"})
    # --- xz2
    def marks(d):
        o = {}
        for t in jl(f"{RUNS}/XZ2/{d}/kab_tokens.jsonl"):
            if t.get("rec") == "token" and t.get("role") != "reference" and t.get("status") == "ok" and "zˤ|z" in (t.get("scores") or {}) and str(t["sym"]).startswith("zˤ"):
                o.setdefault(t["filename"], []).append(t["scores"]["zˤ|z"] > 0)
        return {k: all(v) for k, v in o.items()}
    H, F = marks("HYBRID-XZ"), marks("FLAT-XZ")
    panel = {r["filename"]: r for r in jl(f"{R9}/panels/acq_xz/kab_zx2.jsonl")}
    classes = {"hybrid held-out marked, flat held-out not": [], "both marked": [], "neither marked": [], "flat held-out marked, hybrid not": []}
    for fn in sorted(panel):
        if fn in H and fn in F:
            k = ("hybrid held-out marked, flat held-out not" if H[fn] and not F[fn] else "both marked" if H[fn] and F[fn] else "neither marked" if not H[fn] and not F[fn] else "flat held-out marked, hybrid not")
            classes[k].append(fn)
    for k, fns in classes.items():
        for fn in fns[:3]:
            r = panel[fn]
            cases.append({"schema": "upb-lab-case/1", "id": f"kab-xz2-{fn}", "version": 1, "language": "kab", "kind": "contrast", "category": "held_out_segment", "panel": "xz2",
                          "text": r.get("text", ""), "ipa": r["ipa"], "source": {"filename": fn, "audio": r["audio"]}, "prompt": {"audio": r["prompt_audio"], "ipa": r["prompt_ipa"]},
                          "reference": ref_of({**r, "source": "common_voice"}, "Kabyle (Common Voice)"), "target": {"pair": "zˤ|z", "note": "zˤ was never in the held-out arms' training rows"},
                          "selection": f"probe outcome class '{k}' ({len(fns)} of {len(H)} rows in this class); first 3 by file name"})
    # --- preserve
    gen = json.load(open(f"{RUNS}/R10-HYBRID-XZ/eval/preserve/gen/results.json", encoding="utf-8"))
    pman = {r["filename"]: r for r in jl(f"{RUNS}/R10-HYBRID-XZ/eval/preserve/gen/eval_manifest.jsonl")}
    by_lang, capped = {}, {}
    for r in gen["records"]:
        if r["seed"] != 11:
            continue
        by_lang.setdefault(r["language"], []).append(r["filename"])
        if r.get("hit_max_frames"):
            capped.setdefault(r["language"], []).append(r["filename"])
    for lang in sorted(by_lang):
        picked = [(fn, "first 2 rows of the language in evaluator order") for fn in by_lang[lang][:2]]
        picked += [(fn, "reaches the frame cap in the hybrid held-out arm (EOS failure, shown on purpose)") for fn in capped.get(lang, []) if fn not in by_lang[lang][:2]][:2]
        for fn, why in picked:
            r = pman[fn]
            cases.append({"schema": "upb-lab-case/1", "id": f"{lang}-preserve-{fn}", "version": 1, "language": lang, "kind": "sentence", "category": "trained" if lang in TRAINED else "zero_shot", "panel": "preserve",
                          "text": r.get("text", ""), "ipa": r["ipa"], "source": {"filename": fn, "audio": r["audio"]}, "prompt": {"audio": r["prompt_audio"]}, "reference": ref_of(r), "selection": why})
    with open(f"{out}/cases_focus_20261211.jsonl", "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))

    def model(run, step, weights, what, langs, sub=""):
        base = f"{RUNS}/{sub}{run}" if sub else f"{RUNS}/{run}/train"
        return {"checkpoint": f"{base}/checkpoint_{step:06d}.pt", "index": f"{base}/checkpoint_{step:06d}.json", "weights": weights, "description": what, "trained_languages": langs}
    K = TRAINED + ["kab"]
    models = {"flat-parent": model("W2-FLAT", 8000, "ema", "flat parent, 7 languages, no Kabyle", TRAINED), "hybrid-parent": model("W2-HYBRID", 8000, "ema", "hybrid parent, 7 languages, no Kabyle", TRAINED),
              "flat-seen": model("R10-FLAT-A4K", 1000, "raw", "flat + Kabyle, all segments", K), "hybrid-seen": model("R10-HYBRID-A4K", 1000, "raw", "hybrid + Kabyle, all segments", K),
              "flat-heldout": model("R10-FLAT-XZ", 1000, "raw", "flat + Kabyle WITHOUT zˤ", K), "hybrid-heldout": model("R10-HYBRID-XZ", 1000, "raw", "hybrid + Kabyle WITHOUT zˤ", K),
              "shuffled-heldout": model("R10-SHUF-XZ", 1000, "raw", "shuffled-feature control + Kabyle WITHOUT zˤ", K, sub="FROM-PEER/"),
              "atomic-heldout": model("R10-ATOM-XZ", 1000, "raw", "atomic control + Kabyle WITHOUT zˤ (zˤ = unknown row)", K),
              "latest": {"alias_of": "hybrid-heldout"}}
    json.dump({"models": models}, open(f"{out}/models_focus_20261211.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def std(run, peer=False):
        e = f"{RUNS}/{run}/eval"
        return {"kab": {"gen": f"{e}/kab", "probe": e}, "preserve": {"gen": f"{e}/preserve/gen", "recognition": f"{e}/preserve/recognition.json"}}
    cols = [("flat-parent", {"xz2": "FLAT-PE"}, "PEER-AUDIO/ACQ-FLAT-PE"), ("hybrid-parent", {"xz2": "HYBRID-PE"}, "ACQ-HYBRID-PE"), ("flat-seen", {"xz2": "FLAT-A4K"}, "R10-FLAT-A4K"), ("hybrid-seen", {"xz2": "HYBRID-A4K"}, "R10-HYBRID-A4K"),
            ("flat-heldout", {"xz2": "FLAT-XZ"}, "R10-FLAT-XZ"), ("hybrid-heldout", {"xz2": "HYBRID-XZ"}, "R10-HYBRID-XZ"), ("shuffled-heldout", {"xz2": "SHUF-XZ"}, None), ("atomic-heldout", {"xz2": "ATOM-XZ"}, "R10-ATOM-XZ")]
    columns = []
    for label, x, run in cols:
        ro = {"xz2": {"gen": f"{RUNS}/XZ2/{x['xz2']}/kab", "probe": f"{RUNS}/XZ2/{x['xz2']}"}}
        if run:
            ro.update(std(run))
        columns.append({"label": label, "model": label, "description": models[label]["description"], "readouts": ro})
    cov = [("Kabyle", "ACQUIRED in the acquisition arms (not in the parents)", "pharyngealization, uvular q, gemination", "the only language with calibrated contrast probes in this pack"),
           ("Italian, English, Czech, Hindi, Swahili, Xhosa, Yoruba", "TRAINED (parents and arms)", "stress, length, retroflexes and aspiration (hi), clicks (xh), tones (yo)", "recogniser calibrated per readout's valid_languages; no contrast probes in this pack"),
           ("Kinyarwanda", "NOT TRAINED (zero-shot row of the preservation panel)", "", "exploratory only"),
           ("French, Spanish, Shona, Tamil, Arabic", "NOT in the current UPB foundation", "implosives and labialization (sn), retroflexes (ta), pharyngeals (ar)", "no cases in this pack: the UPB parents were trained on 7 languages; cases can be added as zero-shot once the generation adapter for free text is validated"),
           ("Mixed23 baseline", "not shown", "", "no generation of these panels with complete provenance was found on this worker; the legacy-provenance path of the tool is ready for it")]
    spec = {"title": "UPB Listening Laboratory: focus pack 2026-12-11 (Kabyle acquisition, held-out zˤ, preservation, EOS)", "seed": 11, "condition": "upb_true_cfg2",
            "note": "Private, local. Existing generations only, each checked against its evaluator contract and checkpoint identity. Rows are selected by stated rules, failures included.",
            "listening_candidate": "hybrid-seen", "compare_model": "hybrid-parent",
            "candidate_note": "Hybrid encoder, 7 parent languages + Kabyle acquired in 1,000 steps (seed 1, raw weights). Chosen because it has no frame-cap failure in its standard readout (0 of 551) and the highest acquisition "
                              "among the seed-1 arms; limits: one seed, false alarms on plain z higher than the flat arm, stopping not verified outside the readout panels, languages outside its training are exploratory.",
            "cases": [f"{out}/cases_focus_20261211.jsonl"], "models": f"{out}/models_focus_20261211.json", "columns": columns,
            "coverage": [{"language": a, "status": b, "phenomena": c, "note": d} for a, b, c, d in cov]}
    json.dump(spec, open(f"{out}/spec_focus_20261211.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"cases": len(cases), "classes": {k: len(v) for k, v in classes.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
