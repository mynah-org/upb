"""Kabyle acquisition set (run/kab1), mirroring regression/mk_ta2.py: the Kabyle rows of kab_build.py (already
speaker- and text-disjoint, labels from kab_g2p, no label fix needed) + the SAME replay rows as the Tamil set
(23 languages from data/mls23prompt/proc/{train,test}.jsonl, <= 12 s, hash-sampled 70 train / 10 eval per language:
identical selection code, so identical rows). Writes train.jsonl / eval.jsonl and kab1_audit.json in OUT.
usage: mk_kab1.py OUT"""
import json, sys, hashlib, collections
from pathlib import Path
S = Path.home() / "fable-upb-staging"; O = Path(sys.argv[1])
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
def replay(path, per_lang):  # verbatim from mk_ta2.py
    by = collections.defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        if r["duration"] <= 12: by[r["language"]].append(r)
    return [r for lg in sorted(by) for r in sorted(by[lg], key=lambda r: h(r["filename"]))[:per_lang]]
kt = [json.loads(l) for l in open(O / "kab_train.jsonl")]; ke = [json.loads(l) for l in open(O / "kab_eval.jsonl")]
rt, re_ = replay(S / "data/mls23prompt/proc/train.jsonl", 70), replay(S / "data/mls23prompt/proc/test.jsonl", 10)
for name, rows in (("train", kt + rt), ("eval", ke + re_)):
    open(O / f"{name}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
ta_rt = {json.loads(l)["filename"] for l in open(S / "run/ta2/train.jsonl") if json.loads(l)["language"] != "ta"}
stats = {"kab_train_rows": len(kt), "kab_eval_rows": len(ke), "replay_train_rows": len(rt), "replay_eval_rows": len(re_),
         "replay_languages": len({r["language"] for r in rt}), "replay_train_identical_to_ta2": {r["filename"] for r in rt} == ta_rt,
         "kab_share_of_train_rows": round(len(kt) / (len(kt) + len(rt)), 3)}
json.dump(stats, open(O / "kab1_audit.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(stats))
