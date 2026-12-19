#!/usr/bin/env python3
"""Donor [q] purity audit (Neon #13 Q3 Stage A2, CPU on dgx).
Stratified deterministic sample of donor rows containing q (first 60 in
manifest order with >=1 q occurrence), manifest joined to ar_eval v2
(ipa_flags/source), scored with unchanged ar_probe_score.py.
Reports q|k + ʕ|ħ recall/FA/AUC on REAL donor audio at frozen thr=0.
usage: q_donor_purity.py R1_JSONL AR_EVAL_V2 OUT_DIR"""
import json
import subprocess
import sys
from pathlib import Path

r1_p, ev_p, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
ev = {}
for l in open(ev_p, encoding="utf-8"):
    r = json.loads(l)
    ev[r["filename"]] = r
rows = [json.loads(l) for l in open(r1_p, encoding="utf-8")]
sel = [r for r in rows if "q" in r.get("ipa", "")][:60]
man = []
for r in sel:
    v2 = ev.get(r["filename"])
    assert v2 is not None and v2["ipa"] == r["ipa"], r["filename"]
    man.append({"filename": r["filename"], "audio": r["audio"], "ipa": r["ipa"],
                "ipa_flags": v2["ipa_flags"], "speaker": r.get("speaker", v2.get("speaker")),
                "source": v2["source"], "language": "ar"})
man_p = out_dir / "manifest.jsonl"
man_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in man) + "\n")
cmd = [sys.executable, str(Path.home() / "fable-upb-staging/regression/ar_donor/ar_probe_score.py"),
       str(man_p), str(out_dir / "scored"), "--threads", "5"]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
toks = [json.loads(l) for l in open(out_dir / "scored/tokens.jsonl", encoding="utf-8")]


def auc(pos, neg):
    w = 0.0
    for a in pos:
        for b in neg:
            w += 1.0 if a > b else 0.5 if a == b else 0.0
    return w / (len(pos) * len(neg)) if pos and neg else None


res = {}
for pair in ("q|k", "ʕ|ħ"):
    pos = [t["score"] for t in toks if t["pair"] == pair and t["member"] == "marked"]
    neg = [t["score"] for t in toks if t["pair"] == pair and t["member"] == "plain"]
    rec = sum(t["judged_marked"] for t in toks if t["pair"] == pair and t["member"] == "marked")
    fa = sum(t["judged_marked"] for t in toks if t["pair"] == pair and t["member"] == "plain")
    res[pair] = {"n_pos": len(pos), "n_neg": len(neg), "auc": auc(pos, neg),
                 "recall": rec / len(pos) if pos else None, "fa": fa / len(neg) if neg else None}
print(json.dumps(res, indent=1, ensure_ascii=False))
(out_dir / "purity.json").write_text(json.dumps(res, indent=1) + "\n")
