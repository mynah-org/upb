#!/usr/bin/env python3
"""Weekend DGX2 Saturday-review blinded listening pack (DGX2_PLAN_REVISED.md "Registry holds and Saturday decision":
16-24 blinded families with real / codec anchors, native twins, held-out host and legacy stress cases, and a separate
known Polish positive). Built ONLY from audio that already exists (no generation); CPU. Pattern of
regression/alpha_listen_20261204/alpha_pack.py: opaque names, per-family shuffled A/B/C labels (random.Random(20261205)),
key in hidden/key.json, served/ names no system or stratum.

usage: wk_listen_pack.py OUT_DIR CONFIG.json
CONFIG = {"sections": [{"name": str, "gen": results.json path, "per": per.json path or null, "systems": [model names],
                        "keys": [[role, filename, seed], ...] or null, "pick": {"role_prefix": str, "language": str,
                        "n": int} or null, "real_anchor": bool}], "max_families": 24, "codec_dir": optional dir holding codec/<family>_codec.wav}
Real anchor = the item's reference audio (record "references") when available; codec anchors: run once without
codec_dir, run auto_eval/scripts/codec.py on that pack's hidden/ dir (ref.jsonl -> codec/<family>_codec.wav), then build the
final pack with "codec_dir" pointing there (family ids are deterministic)."""
import hashlib, json, random, shutil, sys
from pathlib import Path

out, cfg = Path(sys.argv[1]), json.load(open(sys.argv[2]))
if (out / "hidden" / "key.json").exists():
    sys.exit(f"refusing to overwrite {out}")
(out / "served").mkdir(parents=True, exist_ok=True); (out / "hidden").mkdir(parents=True, exist_ok=True)
rng = random.Random(20261205)
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
fams, refs = [], []
for sec in cfg["sections"]:
    res = json.load(open(sec["gen"])); base = Path(sec["gen"]).parent
    refmap = {r["filename"]: r.get("audio") for r in res.get("references", [])}
    by = {}
    for r in res["records"]:
        if r["model"] in sec["systems"]:
            by.setdefault((r["role"], r["filename"], r["seed"]), {})[r["model"]] = r
    keys = [tuple(k) for k in sec.get("keys") or []]
    if not keys and sec.get("pick"):
        p = sec["pick"]
        cand = sorted((k for k, v in by.items() if k[0].startswith(p.get("role_prefix", "")) and
                       (not p.get("language") or next(iter(v.values()))["language"] == p["language"]) and
                       all(s in v for s in sec["systems"])), key=lambda k: h(f"{k[1]}|{k[2]}"))
        keys = cand[: p["n"]]
    for k in keys:
        d = by.get(k, {})
        if not all(s in d for s in sec["systems"]):
            continue
        fid = h(f"{sec['name']}|{k}")[:8]
        clips = [(s, str(Path(d[s]["file"]) if Path(d[s]["file"]).is_absolute() else base / d[s]["file"])) for s in sec["systems"]]
        cd = cfg.get("codec_dir")
        if sec.get("real_anchor") and cd and (Path(cd) / "codec" / f"{fid}_codec.wav").exists():
            clips.append(("codec", str(Path(cd) / "codec" / f"{fid}_codec.wav")))
        if sec.get("real_anchor") and refmap.get(k[1]):
            clips.append(("real", refmap[k[1]])); refs.append({"item": fid, "audio": refmap[k[1]], "lang": next(iter(d.values()))["language"],
                                                              "ipa": next(iter(d.values()))["ipa"], "seed": k[2], "condition": sec["name"]})
        rng.shuffle(clips)
        labels = "ABCDEFGH"[: len(clips)]
        entry = {"family": fid, "section": sec["name"], "key": list(k), "language": next(iter(d.values()))["language"],
                 "ipa": next(iter(d.values()))["ipa"], "clips": {}}
        for lab, (s, f) in zip(labels, clips):
            dst = out / "served" / f"{fid}_{lab}.wav"; shutil.copyfile(f, dst)
            entry["clips"][lab] = {"system": s, "source": f}
        fams.append(entry)
order = list(range(len(fams))); rng.shuffle(order)
fams = [fams[i] for i in order][: cfg.get("max_families", 24)]
json.dump({"seed": 20261205, "families": fams}, open(out / "hidden" / "key.json", "w"), ensure_ascii=False, indent=1)
with open(out / "hidden" / "ref.jsonl", "w") as f:
    for r in refs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
served = [{"family": e["family"], "language": e["language"], "ipa": e["ipa"], "clips": sorted(e["clips"])} for e in fams]
json.dump(served, open(out / "served" / "index.json", "w"), ensure_ascii=False, indent=1)
print("families", len(fams), {s: sum(1 for e in fams if e["section"] == s) for s in {e["section"] for e in fams}})
