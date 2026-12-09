"""Quality filter PROPOSAL for the Kabyle subset from the cached STIT scan (stit.scan FLAGS, imported, not copied).
Nothing is dropped from the manifests: this writes the per-speaker table, the proposed rule, and exactly how many
rows / hours / unflagged target tokens it would cost, overall and inside the rows the trainer uses (plan roles).
Proposed rule (row level): drop near_silent, clipped, low_snr (defects the trimming cannot repair). KEEP quiet,
low_speech_share, long_lead / long_trail (level is normalised by the frontend? NOT VERIFIED; silences are trimmed by
UPB_TRIM_SILENCE=0.10,0.15). Speaker level: list speakers whose flagged share (any of the dropped flags or quiet) is
> 50 % for a listening check; never dropped automatically.
usage: kab_quality.py RUN_DIR SCAN_DIR_TRAIN SCAN_DIR_EVAL OUT.json"""
import json, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path.home() / "stit-integration/src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from stit.scan import FLAGS
import kab_g2p
run = Path(sys.argv[1]); DROP = ("near_silent", "clipped", "low_snr")
plan = json.load(open(run / "plan.json"))
used = {it["filename"] for k in ("train_target", "train_twin") for it in plan["roles"][k]}
evalused = {it["filename"] for k in ("eval_seen_word", "eval_novel_word", "eval_twin") for it in plan["roles"][k]}
out = {"rule": {"drop_if_any": list(DROP), "keep": ["quiet", "low_speech_share", "long_lead", "long_trail", "long_internal_pause"],
                "thresholds": "stit.scan.FLAGS"}}
for part, scan in (("train", sys.argv[2]), ("eval", sys.argv[3])):
    rec = {}
    for l in open(Path(scan) / "records.jsonl"):
        r = json.loads(l); rec[r["path"]] = r["measures"]
    rows = [json.loads(l) for l in open(run / f"kab_{part}.jsonl")]
    flagc, spk = collections.Counter(), collections.defaultdict(collections.Counter)
    cost = {"all": collections.Counter(), "in_plan": collections.Counter()}
    keep_tok = {"all": collections.Counter(), "in_plan": collections.Counter()}
    for r in rows:
        m = rec.get(r["audio"]); fl = {f for f, fn in FLAGS.items() if m is not None and fn(m)}
        flagc.update(fl); s = spk[r["speaker"]]; s["rows"] += 1; s["sec"] += r["duration"]
        for f in fl: s[f] += 1
        drop = bool(fl & set(DROP)) or m is None
        toks = collections.Counter()
        for sw, ff in zip(r["spelling"].split(), r["ipa_flags"]):
            ph, _ = kab_g2p.word(sw)
            toks.update(p.replace("ː", "") for p, g in zip(ph, ff) if kab_g2p.is_target(p, g))
        scopes = ["all"] + (["in_plan"] if r["filename"] in (used if part == "train" else evalused) else [])
        for sc in scopes:
            (cost if drop else keep_tok)[sc].update(toks)
            if drop: cost[sc]["_rows"] += 1; cost[sc]["_sec"] += r["duration"]
        if drop: s["dropped"] += 1
    sp = {k: {"rows": v["rows"], "minutes": round(v["sec"] / 60, 1), **{f: v[f] for f in FLAGS if v[f]}, "dropped": v["dropped"],
              "flagged_share": round(max(v[f] for f in (*DROP, "quiet")) / v["rows"], 2) if v["rows"] else 0} for k, v in spk.items()}
    out[part] = {"rows": len(rows), "flags": dict(flagc), "scanned": len(rec),
                 "cost": {sc: {"rows": c["_rows"], "minutes": round(c["_sec"] / 60, 1),
                               "target_tokens_lost": {k: v for k, v in c.items() if not k.startswith("_")},
                               "target_tokens_kept": dict(keep_tok[sc])} for sc, c in cost.items()},
                 "speakers_for_listening": {k: v for k, v in sorted(sp.items(), key=lambda x: -x[1]["flagged_share"]) if v["flagged_share"] > 0.5},
                 "per_speaker": sp}
json.dump(out, open(sys.argv[4], "w"), ensure_ascii=False, indent=1)
for part in ("train", "eval"):
    o = out[part]; print(part, "flags", o["flags"]); print("  cost", json.dumps(o["cost"], ensure_ascii=False)); print("  speakers >50% flagged", {k: (v["rows"], v["flagged_share"]) for k, v in o["speakers_for_listening"].items()})
