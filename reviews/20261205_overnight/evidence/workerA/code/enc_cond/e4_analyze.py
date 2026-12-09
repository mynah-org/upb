#!/usr/bin/env python3
"""E4 analysis: released UPB-23 seed1 vs the clean-conditioning retrain vs the backbone token table ("teacher"), same
items and seeds, CLEAN conditioning only (data/mls23clean/test: continuation splits + independent reader prompts).
Inputs: the free-running run (eval_cpe_heldout.py results.json) and its per.json (score_recognition.py, wav2vec2
espeak recogniser). Per language and model: PER, first-phone error (first reference phone not matched by an equal
recognised phone in the minimum-edit alignment), empty outputs, frame-cap hits, frames, voice_cos (preservation.py's
log-mel statistic cosine vs the real target recording; coarse timbre proxy, not speaker verification). Paired deltas
(clean - seed1, seed1 - teacher, clean - teacher) with 95 % item-cluster bootstrap CIs (2000 resamples, seed 20261203).
Calibrated languages (cs de en es fr it) are reported apart; only they can support a conclusion; all others are
exploratory. No aggregate score: dimensions stay in separate columns.
usage: e4_analyze.py GEN_DIR(with results.json, per.json) CLEAN_TEST_JSONL OUT_PREFIX RUN_RESULTS_JSON"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/gabriele/fable-upb-staging/fable-experiments/r1_acquisition")
from preservation import cos, logmel_stats  # noqa: E402

GEN, TEST, OUTP, RUNRES = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
CAL = ["cs", "de", "en", "es", "fr", "it"]
for ext in (".txt", ".json"):
    if Path(str(OUTP) + ext).exists():
        sys.exit(f"{OUTP}{ext} exists: refusing to overwrite")
run = json.loads((GEN / "results.json").read_text())
per = json.loads((GEN / "per.json").read_text())
test = {json.loads(l)["filename"]: json.loads(l) for l in open(TEST, encoding="utf-8") if l.strip()}
# contract check of the evaluated items: no prompt may be (part of) its own target
viol = [r["filename"] for r in run["references"] if test.get(r["filename"], {}).get("prompt_audio") == r["audio"]]
rec_by = {(r["model"], r["filename"], r["seed"]): r for r in run["records"]}


def first_phone_ok(ref, hyp):
    n, m = len(ref), len(hyp)
    if n == 0:
        return None
    if m == 0:
        return False
    D = np.zeros((n + 1, m + 1), dtype=int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, match0 = n, m, False
    while i > 0 and j > 0:  # backtrace; record whether ref[0] is aligned to an equal hyp symbol
        if D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if i == 1:
                match0 = ref[0] == hyp[j - 1]
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return bool(match0)


real = {r["filename"]: logmel_stats(Path(r["audio"])) for r in run["references"]}
rows = []
for it in per["items"]:
    model = it["condition"].split("@")[0]
    key = (model, it["filename"], it["seed"])
    rec = rec_by.get(key, {})
    wav = GEN / rec["file"] if rec.get("file") else None
    vc = cos(logmel_stats(wav), real.get(it["filename"])) if wav and wav.exists() else None
    rows.append({"model": model, "filename": it["filename"], "seed": it["seed"], "language": it["language"],
                 "per": it["edits"] / max(1, it["ref_len"]), "first_err": (None if (f := first_phone_ok(it["ref"], it["hyp"])) is None else (not f)),
                 "empty": len(it["hyp"]) == 0, "cap": bool(it.get("hit_max_frames", rec.get("hit_max_frames"))),
                 "frames": it.get("frames", rec.get("frames")), "voice_cos": vc})
models = sorted({r["model"] for r in rows})
names = {"teacher": "teacher"}
s1 = next(m for m in models if m.startswith("upb23_seed1")); cl = next(m for m in models if m.startswith("upb23_clean"))
ov = next((m for m in models if m.startswith("upb23_ovlctl")), None)
PAIRS = [(cl, s1), (s1, "teacher"), (cl, "teacher")] + ([(cl, ov), (ov, s1)] if ov else [])
SHOW = ["teacher", s1, cl] + ([ov] if ov else [])
idx = {(r["model"], r["filename"], r["seed"]): r for r in rows}
rng = np.random.default_rng(20261203)


def paired(langs, a, b, field):
    items = defaultdict(list)
    for r in rows:
        if r["model"] == a and r["language"] in langs:
            o = idx.get((b, r["filename"], r["seed"]))
            if o is not None and r[field] is not None and o[field] is not None:
                items[r["filename"]].append(float(r[field]) - float(o[field]))
    keys = sorted(items)
    if len(keys) < 3:
        return {"n_items": len(keys), "mean": None, "ci95": None}
    vals = [np.mean(items[k]) for k in keys]
    bs = [np.mean([vals[i] for i in rng.integers(0, len(vals), len(vals))]) for _ in range(2000)]
    return {"n_items": len(keys), "mean": float(np.mean(vals)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def level(langs, m, field):
    v = [float(r[field]) for r in rows if r["model"] == m and r["language"] in langs and r[field] is not None]
    return float(np.mean(v)) if v else None


fields = ["per", "first_err", "empty", "cap", "frames", "voice_cos"]
langs_all = sorted({r["language"] for r in rows})
groups = {"calibrated_pooled": CAL, **{lg: [lg] for lg in langs_all}, "exploratory_pooled": [l for l in langs_all if l not in CAL]}
table = {}
for g, ls in groups.items():
    table[g] = {"calibrated": all(l in CAL for l in ls), "levels": {m: {f: level(ls, m, f) for f in fields} for m in models},
                "paired": {f"{a}-{b}": {f: paired(ls, a, b, f) for f in fields} for a, b in PAIRS}}
out = {"status": "COMPLETE", "models": models, "conditioning": "clean only (data/mls23clean/test.jsonl)",
       "contract_violations": viol, "items": run.get("items"), "seeds": run.get("seeds"),
       "recogniser_valid_languages": per.get("valid_languages"), "real_speech_floor": per.get("real_speech_floor"),
       "calibrated_languages": CAL, "table": table, "gen_dir": str(GEN)}
Path(str(OUTP) + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
fmt = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
pc = lambda p: "-" if p["mean"] is None else f"{p['mean']:+.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}] n={p['n_items']}"
L = [f"E4 clean-conditioning retrain vs released UPB-23 seed1 vs backbone table; CLEAN conditioning only; contract violations: {len(viol)}",
     f"columns a/b/c[/d] = {SHOW}; dCond = clean - overlap-control retrain (same targets/hours; isolates the conditioning); seeds {run.get('seeds')}; calibrated = {CAL} (only these can support a conclusion)", ""]
for title, gs in (("CALIBRATED", ["calibrated_pooled"] + [l for l in langs_all if l in CAL]),
                  ("EXPLORATORY (recogniser not calibrated; does not decide)", ["exploratory_pooled"] + [l for l in langs_all if l not in CAL])):
    L.append(title)
    L.append(f"{'group':<20} {'PER':<24} {'dPER clean-s1':<34} {'dPER s1-teacher':<34} {'dPER dCond':<34} {'firstErr':<22} {'dFirst clean-s1':<34} {'dFirst dCond':<34} {'empty':<20} {'cap':<20} {'frames':<16} {'voice_cos':<24}")
    for g in gs:
        c = table[g]; lv = c["levels"]
        tri = lambda f, d=3: "/".join(fmt(lv[m][f], d) for m in SHOW)
        dc = c['paired'].get(f'{cl}-{ov}') if ov else None
        L.append(f"{g:<20} {tri('per'):<24} {pc(c['paired'][f'{cl}-{s1}']['per']):<34} {pc(c['paired'][f'{s1}-teacher']['per']):<34} {(pc(dc['per']) if dc else '-'):<34} {tri('first_err', 2):<22} "
                 f"{pc(c['paired'][f'{cl}-{s1}']['first_err']):<34} {(pc(dc['first_err']) if dc else '-'):<34} {tri('empty', 2):<20} {tri('cap', 2):<20} {tri('frames', 0):<16} {tri('voice_cos', 3):<24}")
    L.append("")
Path(str(OUTP) + ".txt").write_text("\n".join(L) + "\n")
RUNRES.write_text(json.dumps({"status": "COMPLETE", "table_txt": str(OUTP) + ".txt", "table_json": str(OUTP) + ".json",
                              "contract_violations": len(viol),
                              "calibrated_pooled_dPER_clean_minus_seed1": table["calibrated_pooled"]["paired"][f"{cl}-{s1}"]["per"],
                              "calibrated_pooled_dPER_clean_minus_ovlctl": table["calibrated_pooled"]["paired"].get(f"{cl}-{ov}", {}).get("per") if ov else None}, indent=1) + "\n")
print("\n".join(L))
