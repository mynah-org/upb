import json, sys, collections
from pathlib import Path
S = Path.home() / "fable-upb-staging"; U = S / "regression/u7_redundancy"
sys.path.insert(0, str(U)); sys.path[:0] = [str(S / "fable-experiments"), str(S / "regression/reuse_h1"), str(S / "regression/kab_acq")]
from u7_evalsets import n_unflagged
kab = [json.loads(l) for l in open(S / "run/kab1b/kab_eval.jsonl")]
sel = json.load(open(U / "selection_frozen.json"))
def spk_from(x, acc):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("speaker", "speakers") and isinstance(v, (list, str)):
                for s in ([v] if isinstance(v, str) else v):
                    if isinstance(s, str): acc.add(s)
            spk_from(v, acc)
    elif isinstance(x, list):
        for v in x:
            if isinstance(v, str) and v.startswith(("kab-", "ar-")): acc.add(v)
            else: spk_from(v, acc)
train_spk = set(); spk_from(sel, train_spk)
print("selection speakers found", len(train_spk), list(train_spk)[:3])
# also full kab train speakers
ktr = {json.loads(l)["speaker"] for l in open(S / "run/kab1b/train.jsonl")}
ev = json.load(open(U / "eval_items.json"))["items"]
ev_spk = {i["speaker"] for i in ev if i["role"] == "kab_q"}
ev_files = {i["filename"] for i in ev}
# prompt files used in eval_items too
ev_prompts = {i["voices"].get("host") for i in ev}
print("kab_eval rows", len(kab), "speakers", len({r["speaker"] for r in kab}))
print("kab_eval spk in kab train", len({r["speaker"] for r in kab} & ktr), "in selection", len({r["speaker"] for r in kab} & train_spk))
print("eval_items kab_q speakers", len(ev_spk))
pool = [r for r in kab if r["speaker"] not in ev_spk and r["speaker"] not in train_spk and r["speaker"] not in ktr and 2.0 <= r["duration"] <= 15.0]
by = collections.defaultdict(list)
for r in pool: by[r["speaker"]].append(r)
print("fresh speakers", len(by), "rows", len(pool))
multi = {s for s, rs in by.items() if len(rs) >= 2}
print("fresh speakers with >=2 rows (own prompt possible)", len(multi))
def cls(r):
    q, k = n_unflagged(r, "q"), n_unflagged(r, "k")
    return q, k
cq = sum(1 for s in multi if any(cls(r)[0] >= 1 for r in by[s]))
ck = sum(1 for s in multi if any(cls(r)[0] == 0 and cls(r)[1] >= 1 and "q" not in r["ipa"] for r in by[s]))
print("multi-row fresh speakers with a q row", cq, "with a plain-only k row", ck)
# all speakers incl single-row (prompt from other row impossible)
ckall = sum(1 for s in by if any(cls(r)[0] == 0 and cls(r)[1] >= 1 and "q" not in r["ipa"] for r in by[s]))
cqall = sum(1 for s in by if any(cls(r)[0] >= 1 for r in by[s]))
print("any fresh speakers: q", cqall, "plain-k", ckall)
cnt = collections.Counter(len(v) for v in by.values()); print("rows/speaker hist", sorted(cnt.items())[:15])
# eval_items speakers: q and plain k availability among them (rows not used)
