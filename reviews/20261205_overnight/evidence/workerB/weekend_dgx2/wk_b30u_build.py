#!/usr/bin/env python3
"""Weekend DGX2 B30U plan (PREREG_B30U.md): upweighted lost-cell consolidation. CPU, deterministic (seed 20261201).
Start from the frozen B30M plan (weekend/shared/joint/targeted: 150 ta target + 150 ta twin + 150 kab target + 150 kab twin
rows, 480 targeted replay positions). Replay positions are kept IDENTICAL. In each donor block 75 of the 300 rows (25 %)
are replaced by unused specialist training rows carrying the cells the merge lost:
  Tamil : 75 ta twin rows (plain l) WITHOUT ɻ are replaced by unused run/ta3 train_target rows that carry ɻ (every ta3
          target row carries ɭ) -> more ɻ and ɭ carriers; 75 plain l twins stay for the ɭ|l contrast;
  Kabyle: 75 kab twin rows WITHOUT q and WITHOUT ðˤ are replaced by unused run/kab1c train_target rows (all carry ðˤ),
          preferring rows that also carry q -> more ðˤ carriers, q|k carriers kept (never removed).
Each replacement matches the duration bin of the row it replaces (<3, 3-6, 6-10, >=10 s) where possible. Same exclusions
as wk_b30_build.py (eval names / speakers, stress speakers / sentences, viability = in the manifests, <= 20 s, trainer
prompt; audio / prompt hash screen against eval and stress audio). Outputs OUT/{plan.json,train.jsonl,eval.jsonl,used.jsonl}
+ OUT/EXPOSURE.json (carrier counts before / after, frames, unique rows; frames within 5 % of B30M required).
usage: wk_b30u_build.py OUT_DIR"""
import collections, hashlib, json, random, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(S / "fable-experiments")]
out = Path(sys.argv[1])
if out.exists():
    sys.exit(f"refusing to overwrite {out}")
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
SEED = 20261201; N_REP = 75
J = S / "weekend/shared/joint/targeted"; base = json.load(open(J / "plan.json")); R = base["roles"]
pta, pkb = json.load(open(S / "run/ta3/plan.json")), json.load(open(S / "run/kab1c/plan.json"))
man = {}
for m in (S / "run/kab1c/train.jsonl", S / "run/ta3/train.jsonl"):
    for r in rd(m):
        man.setdefault(r["filename"], r)
from upb_iface.data import assign_prompts  # noqa: E402
mrows = list(man.values())
own = {r["filename"]: r["prompt_audio"] for r in mrows if r.get("prompt_audio")}
assigned, _ = assign_prompts(mrows, mrows, SEED)
prompt_of = {r["filename"]: own.get(r["filename"], r.get("prompt_audio")) for r in assigned}
ev_names, ev_spk, ev_audio = set(), set(), set()
for p in (S / "run/ta3_x/plan.json", S / "run/kab1c_x/plan.json", S / "run/ta3/plan.json", S / "run/kab1c/plan.json"):
    for k, v in json.load(open(p))["roles"].items():
        if k.startswith("eval"):
            for x in v:
                ev_names.add(x["filename"])
                if x["language"] in ("ta", "kab"):
                    ev_spk.add(x["speaker"])
items = json.load(open(S / "regression/cumulative3/cmerge_items.json"))["items"] + json.load(open(S / "regression/u7_redundancy/eval_items.json"))["items"]
for f in ("dev.json", "hold.json", "stress.json"):
    items += json.load(open(S / "weekend/shared" / f))["items"]
for it in items:
    ev_names.add(it.get("filename", it["id"]))
    if it["language"] in ("ta", "kab") and it.get("speaker"):
        ev_spk.add(it["speaker"])
    for a in [it.get("audio")] + list(it.get("voices", {}).values()):
        if a and Path(a).exists():
            ev_audio.add(sha(a))
dur = lambda r: float(man[r["filename"]].get("duration") or 0)
dbin = lambda r: 0 if dur(r) < 3 else 1 if dur(r) < 6 else 2 if dur(r) < 10 else 3
_h = {}
def hclash(fn):
    for a in (man[fn]["audio"], prompt_of.get(fn)):
        if a and Path(a).exists():
            if a not in _h:
                _h[a] = sha(a)
            if _h[a] in ev_audio:
                return True
    return False
used = {r["filename"] for k in ("train_target", "train_twin", "train_replay") for r in R[k]}
def viable(r):
    fn = r["filename"]
    return (fn in man and fn not in used and fn not in ev_names and r.get("speaker") not in ev_spk and dur(r) <= 20.0
            and prompt_of.get(fn) and not hclash(fn))
import unicodedata
MOD = set("ːˑʰʲʷˤ̃ʼ")
def phones(t):
    out, cur = [], ""
    for ch in unicodedata.normalize("NFC", t.replace("ˈ", "").replace("ˌ", "")):
        if ch.isspace():
            if cur: out.append(cur)
            cur = ""; continue
        if unicodedata.combining(ch) or ch in MOD or ch == "͡" or cur.endswith("͡"):
            cur += ch
        else:
            if cur: out.append(cur)
            cur = ch
    if cur: out.append(cur)
    return set(out)
rng = random.Random(SEED)
target, twin = list(R["train_target"]), list(R["train_twin"])
log = []
def replace(lang, out_pred, pool, prefer):
    pos = [i for i, r in enumerate(twin) if r is not None and r["language"] == lang and out_pred(r)]
    pos = sorted(pos, key=lambda i: hashlib.sha256(f"b30u|{twin[i]['filename']}".encode()).hexdigest())
    cov = collections.Counter(p for r in target + [x for x in twin if x is not None] if r["language"] == lang for p in phones(man[r["filename"]].get("ipa") or r["text"]))
    keep_pos = []
    for i in pos:   # coverage guard: never remove the sole carrier of a phone in this language (STIT phone inventory)
        ph = phones(man[twin[i]["filename"]].get("ipa") or twin[i]["text"])
        if any(cov[x] <= 1 for x in ph):
            log.append({"pos": i, "lang": lang, "replaced": False, "reason": "sole carrier of a phone (coverage kept)"}); continue
        for x in ph: cov[x] -= 1
        keep_pos.append(i)
        if len(keep_pos) >= N_REP: break
    pos = keep_pos
    cand = [r for r in pool if viable(r)]
    rng.shuffle(cand); cand.sort(key=lambda r: not prefer(r))
    taken = set(); new = []
    for i in pos:
        c = next((r for r in cand if r["filename"] not in taken and dbin(r) == dbin(twin[i])), None) or next((r for r in cand if r["filename"] not in taken), None)
        if c is None:
            log.append({"pos": i, "lang": lang, "replaced": False}); continue
        taken.add(c["filename"]); log.append({"lang": lang, "out": twin[i]["filename"], "in": c["filename"], "bin_out": dbin(twin[i]), "bin_in": dbin(c)})
        new.append((i, c))
    for i, c in new:
        twin[i] = None; target.append(c)
    return len(new)
n_ta = replace("ta", lambda r: "ɻ" not in r["text"], pta["roles"]["train_target"], lambda r: "ɻ" in r["text"])
n_kb = replace("kab", lambda r: "q" not in r["text"] and "ðˤ" not in r["text"], pkb["roles"]["train_target"], lambda r: "q" in r["text"])
twin = [r for r in twin if r is not None]
def carriers(rows):
    c = collections.Counter()
    for r in rows:
        t = r["text"]
        if r["language"] == "ta":
            c["ta_ɻ"] += "ɻ" in t; c["ta_ɭ"] += "ɭ" in t; c["ta_l_plain_twin"] += r.get("true_symbol") == "l"
        else:
            c["kab_ðˤ"] += "ðˤ" in t; c["kab_q"] += "q" in t; c["kab_ħ"] += "ħ" in t; c["kab_h_rows"] += "h" in t.replace("ħ", "")
    return dict(c)
roles = {**R, "train_target": target, "train_twin": twin}
fr = lambda rows: round(sum(dur(r) for r in rows) * 12.5)
before, after = R["train_target"] + R["train_twin"], target + twin
rep = {"rule": __doc__.split("usage")[0].strip(), "replaced": {"ta": n_ta, "kab": n_kb}, "log": log,
       "carriers_before": carriers(before), "carriers_after": carriers(after),
       "rows_before": len(before), "rows_after": len(after), "unique_after": len({r["filename"] for r in after}),
       "target_frames_before": fr(before), "target_frames_after": fr(after), "replay_identical": roles["train_replay"] == R["train_replay"]}
rep["frames_rel_diff"] = round(abs(rep["target_frames_after"] - rep["target_frames_before"]) / rep["target_frames_before"], 4)
rep["status"] = "PASS" if (n_ta == N_REP and n_kb == N_REP and rep["frames_rel_diff"] <= .05 and rep["replay_identical"]
                           and rep["carriers_after"]["kab_q"] >= rep["carriers_before"]["kab_q"] and rep["unique_after"] == rep["rows_after"]) else "FAIL"
out.mkdir(parents=True)
plan = {**base, "roles": roles, "audit": {**base["audit"], "arm": "b30u_upweight", "derived_from_b30m_plan": sha(J / "plan.json"), "construction_b30u": __doc__}}
(out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
(out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mrows))
(out / "eval.jsonl").write_text("")
(out / "used.jsonl").write_text("".join(json.dumps(man[r["filename"]], ensure_ascii=False) + "\n" for r in after + roles["train_replay"]))
rep["plan_sha256"] = sha(out / "plan.json")
(out / "EXPOSURE.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({k: rep[k] for k in ("status", "replaced", "carriers_before", "carriers_after", "rows_after", "unique_after", "frames_rel_diff", "replay_identical", "plan_sha256")}, ensure_ascii=False))
