#!/usr/bin/env python3
"""DEVX (EXPLORATORY; PREREG_DEVX.md) panel builder, CPU. Candidate utterances: every Tamil / Kabyle manifest row under run/
and data/ta2_realign with IPA and audio, whose SPEAKER is in no training role / train manifest used tonight (B11/ta3, KC /
kab1c, kab1 / kab1b, ta / ta2, U7 / CUM / B30 plans, ta2_realign) and in none of dev / hold / stress, and whose file is not in
them either. Selection (Kabyle only - Tamil reachable units are too few: 1 speaker): every candidate whose IPA carries q or
ðˤ (marked members of the two deciding Kabyle cells) plus, as plain members, candidates carrying k or ð without q / ðˤ up to
150, ordered by sha256("devx|" + filename). Prompt = another utterance of the same speaker (assign_prompts over the
speakers' own rows, seed 20261201); items without a same-speaker prompt are dropped. Writes OUT/devx.json (cmerge-items
schema), OUT/devx_manifest.jsonl (source rows, for the probe scorer), OUT/DEVX_REPORT.json (counts per cell).
usage: devx_build.py OUT_DIR"""
import collections, glob, hashlib, json, os, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(S / "fable-experiments")]
from upb_iface.data import assign_prompts  # noqa: E402
out = Path(sys.argv[1])
if out.exists():
    sys.exit(f"refusing to overwrite {out}")
def rl(f):
    o = []
    try:
        for l in open(f, encoding="utf-8"):
            try:
                r = json.loads(l)
                if isinstance(r, dict) and "filename" in r: o.append(r)
            except Exception: pass
    except Exception: pass
    return o
mfs = [f for f in glob.glob(str(S / "run/**/*.jsonl"), recursive=True) if os.path.isfile(f)] + glob.glob(str(S / "data/ta2_realign/*.jsonl"))
rows = {}
for f in mfs:
    for r in rl(f):
        if r.get("language") in ("ta", "kab") and r.get("ipa") and r.get("audio"): rows.setdefault(r["filename"], r)
train_spk, train_fn = {"ta": set(), "kab": set()}, set()
plans = glob.glob(str(S / "run/**/plan.json"), recursive=True) + glob.glob(str(S / "weekend/shared/joint*/**/plan.json"), recursive=True) + glob.glob(str(S / "weekend/shared/joint*/plan.json"))
for p in plans:
    try: R = json.load(open(p))["roles"]
    except Exception: continue
    for k, v in R.items():
        if k.startswith("train"):
            for x in v:
                if isinstance(x, dict) and x.get("language") in ("ta", "kab"): train_spk[x["language"]].add(x.get("speaker")); train_fn.add(x.get("filename"))
for f in mfs:
    if "train" in os.path.basename(f) or "ta2_realign" in f:
        for r in rl(f):
            if r.get("language") in ("ta", "kab"): train_spk[r["language"]].add(r.get("speaker")); train_fn.add(r["filename"])
held = {}
for sp in ("dev", "hold", "stress"):
    for it in json.load(open(S / f"weekend/shared/{sp}.json"))["items"]: held[it["filename"]] = it.get("speaker")
held_spk = set(held.values())
cand = [r for r in rows.values() if r["speaker"] not in train_spk[r["language"]] and r["filename"] not in train_fn and r["filename"] not in held
        and r["speaker"] not in held_spk and os.path.exists(r["audio"])]
reach = {"ta": {s: sum(1 for r in cand if r["language"] == "ta" and s in r["ipa"]) for s in ("ɻ", "ɭ", "ʈ")},
         "kab": {s: sum(1 for r in cand if r["language"] == "kab" and s in r["ipa"]) for s in ("q", "ðˤ", "ħ")},
         "speakers": {L: len({r["speaker"] for r in cand if r["language"] == L}) for L in ("ta", "kab")}, "utterances": dict(collections.Counter(r["language"] for r in cand))}
kab = [r for r in cand if r["language"] == "kab"]
spk_rows = collections.defaultdict(list)
for r in kab: spk_rows[r["speaker"]].append(r)
asg, _ = assign_prompts(kab, kab, 20261201)
prompt = {r["filename"]: r.get("prompt_audio") for r in asg}
h = lambda r: hashlib.sha256(("devx|" + r["filename"]).encode()).hexdigest()
marked = sorted([r for r in kab if ("q" in r["ipa"] or "ðˤ" in r["ipa"]) and prompt.get(r["filename"])], key=h)
plain = sorted([r for r in kab if not ("q" in r["ipa"] or "ðˤ" in r["ipa"]) and ("k" in r["ipa"] or "ð" in r["ipa"]) and prompt.get(r["filename"])], key=h)[:150]   # plain-only utterances capped at 150 (marked utterances also carry plain k / ð tokens)
sel = marked + plain
items = [{"id": "kab__devx__" + r["filename"], "filename": r["filename"], "role": "eval_seen_word", "language": "kab", "speaker": r["speaker"], "ipa": r["ipa"],
          "audio": r["audio"], "voices": {"host": prompt[r["filename"]]}, "plan": "DEVX (exploratory)"} for r in sel]
out.mkdir(parents=True)
json.dump({"schema": "cmerge-items/1+devx", "split": "devx_exploratory", "items": items}, open(out / "devx.json", "w"), ensure_ascii=False, indent=1)
with open(out / "devx_manifest.jsonl", "w", encoding="utf-8") as f:
    for r in sel: f.write(json.dumps(r, ensure_ascii=False) + "\n")
rep = {"rule": __doc__.split("usage")[0].strip(), "reachable_candidates": reach, "selected": len(items), "selected_marked_q": sum("q" in r["ipa"] for r in sel),
       "selected_marked_dz": sum("ðˤ" in r["ipa"] for r in sel), "selected_with_k": sum("k" in r["ipa"] for r in sel), "selected_with_d": sum("ð" in r["ipa"].replace("ðˤ", "") for r in sel),
       "selected_speakers": len({r["speaker"] for r in sel}), "prompt_missing_dropped": sum(1 for r in kab if not prompt.get(r["filename"])),
       "devx_sha256": hashlib.sha256((out / "devx.json").read_bytes()).hexdigest()}
json.dump(rep, open(out / "DEVX_REPORT.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "rule"}, ensure_ascii=False))
