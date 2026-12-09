"""Preflight / smoke manifests for kr_realign.sh: small subsets of data/kab_realign (Kabyle rows in same-speaker pairs so
each gets an independent prompt; replay rows with their own split prompt). data/kab_realign_preflight/. CPU, seconds."""
import json, collections
from pathlib import Path
S = Path.home() / "fable-upb-staging"; I = S / "data/kab_realign"; O = S / "data/kab_realign_preflight"
if O.exists(): raise SystemExit("exists")
rd = lambda p: [json.loads(l) for l in open(p)]
def pairs(rows, k):
    by = collections.defaultdict(list)
    for r in rows: by[r["speaker"]].append(r)
    out = []
    for sp in sorted(by):
        if len(by[sp]) >= 2: out += by[sp][:2]
        if len(out) >= k: break
    return out
tr = rd(I / "train.jsonl"); dv = rd(I / "dev.jsonl"); ro = rd(I / "train_replay_only.jsonl")
rep = [r for r in ro if r.get("self_prompt") and r.get("prompt_audio")][:8]
t = pairs([r for r in tr if r["language"] == "kab"], 8) + rep
d = pairs([r for r in dv if r["language"] == "kab"], 4) + [r for r in dv if r["language"] != "kab" and r.get("self_prompt") and r.get("prompt_audio")][:4]
O.mkdir()
for n, rows in (("train", t), ("train_replay_only", rep + [r for r in ro if r.get("self_prompt") and r.get("prompt_audio")][8:16]), ("dev", d)):
    open(O / f"{n}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); print(n, len(rows))
