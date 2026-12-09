#!/usr/bin/env python3
"""Weekend DGX2 B30 joint consolidation plans (DGX2_PLAN_REVISED.md B30; PREREG_B30.md). CPU, deterministic.
Two arms with identical target/twin rows, identical optimizer seed and identical replay positions except 96:
  uniform  : 300 Tamil (150 train_target + 150 train_twin of run/ta3) + 300 Kabyle (150 + 150 of run/kab1c) viable
             rows; 480 replay positions from the union of the corrected ta3 / kab1c replay pools, stratified by language
             (largest remainder, pool-proportional), random rows inside each language (seed 20261201)
  targeted : the same, except 96 of the positions in the Polish and F-divergent languages (pl es it nl pt) are replaced
             by unused rows of the SAME language and SAME duration bin (<3, 3-6, 6-10, >=10 s) with the highest
             enrichment score = adjacent identical vowel nuclei (vowel-repeat opportunities) + short (< 3 s) + vowel-final
Exclusions (both arms): every eval filename (ta3_x / kab1c_x eval roles, cmerge items, u7 eval items, weekend dev/hold/
stress), every eval speaker of Tamil / Kabyle target data, the stress keys' speakers / families (MLS speaker prefix, e.g.
pl__3492_*), rows longer than 20 s or missing from the manifests. Audio-hash check: no training row's audio or assigned
prompt (assign_prompts of the trainer, same seed) shares a sha256 with any eval / stress audio or prompt.
Outputs OUT/{uniform,targeted}/{plan.json,train.jsonl,eval.jsonl,used.jsonl} + OUT/EXPOSURE.json (unique counts, frames,
language, duration-bin and target/twin mix; arms must match within 5 % on unique rows and replay frames).
usage: wk_b30_build.py OUT_DIR"""
import collections, hashlib, json, random, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(S / "fable-experiments")]
out = Path(sys.argv[1])
if out.exists():
    sys.exit(f"refusing to overwrite {out}")
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
SEED = 20261201; TARGET_LANGS = ["pl", "es", "it", "nl", "pt"]; N_REPLACE = 96; N_REPLAY = 480; N_DONOR = 150
pta, pkb = json.load(open(S / "run/ta3/plan.json")), json.load(open(S / "run/kab1c/plan.json"))
assert pta["status"] == pkb["status"] == "PASS"
man = {}
for m in (S / "run/kab1c/train.jsonl", S / "run/ta3/train.jsonl"):
    for r in rd(m):
        man.setdefault(r["filename"], r)
from upb_iface.data import assign_prompts  # noqa: E402
mrows = list(man.values())
own = {r["filename"]: r["prompt_audio"] for r in mrows if r.get("prompt_audio")}   # as the trainer: manifest prompts win
assigned, _ = assign_prompts(mrows, mrows, SEED)
prompt_of = {r["filename"]: own.get(r["filename"], r.get("prompt_audio")) for r in assigned}
# ---------------------------------------------------------------- exclusions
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
stress = json.load(open(S / "weekend/shared/stress.json"))["items"]
for it in items:
    ev_names.add(it.get("filename", it["id"]))
    if it["language"] in ("ta", "kab") and it.get("speaker"):
        ev_spk.add(it["speaker"])
    for a in [it.get("audio")] + list(it.get("voices", {}).values()):
        if a and Path(a).exists():
            ev_audio.add(sha(a))
st_prefix = {"_".join(it["filename"].split("_")[:3]) + "_" for it in stress}   # e.g. pl__3492_ (MLS speaker)
st_text = {" ".join(it["ipa"].split()) for it in stress}
def excluded(r):
    fn = r["filename"]
    return (fn in ev_names or r.get("speaker") in ev_spk or any(fn.startswith(p) for p in st_prefix)
            or " ".join(r.get("text", "").split()) in st_text or fn not in man or float(man[fn].get("duration") or 0) > 20.0 or not prompt_of.get(fn))  # viable = has a trainer prompt
# ---------------------------------------------------------------- donors
rng = random.Random(SEED)
def pick(rows, n):
    ok = [r for r in rows if not excluded(r)]
    assert len(ok) >= n, (len(ok), n)
    return [ok[i] for i in sorted(rng.sample(range(len(ok)), n))]
donor = {"ta": {"train_target": pick(pta["roles"]["train_target"], N_DONOR), "train_twin": pick(pta["roles"]["train_twin"], N_DONOR)},
         "kab": {"train_target": pick(pkb["roles"]["train_target"], N_DONOR), "train_twin": pick(pkb["roles"]["train_twin"], N_DONOR)}}
# ---------------------------------------------------------------- replay (audio / prompt hash screened up front)
_h = {}
def hclash(fn):
    for a in (man[fn]["audio"], prompt_of.get(fn)):
        if a and Path(a).exists():
            if a not in _h:
                _h[a] = sha(a)
            if _h[a] in ev_audio:
                return True
    return False
hash_excluded = []
pool, seen = [], set()
for r in pta["roles"]["train_replay"] + pkb["roles"]["train_replay"]:
    if r["filename"] in seen or r["language"] in ("ta", "kab") or excluded(r):
        continue
    if hclash(r["filename"]):
        hash_excluded.append(r["filename"]); continue
    seen.add(r["filename"]); pool.append(r)
by_lang = collections.defaultdict(list)
for r in pool:
    by_lang[r["language"]].append(r)
tot = len(pool); quota = {L: N_REPLAY * len(v) / tot for L, v in by_lang.items()}
base_q = {L: int(q) for L, q in quota.items()}
for L in sorted(quota, key=lambda L: -(quota[L] - base_q[L]))[: N_REPLAY - sum(base_q.values())]:
    base_q[L] += 1
uniform = []
for L in sorted(by_lang):
    rows = by_lang[L]; idx = sorted(rng.sample(range(len(rows)), base_q[L])); uniform += [rows[i] for i in idx]
assert len(uniform) == N_REPLAY
dur = lambda r: float(man[r["filename"]].get("duration") or 0)
dbin = lambda r: 0 if dur(r) < 3 else 1 if dur(r) < 6 else 2 if dur(r) < 10 else 3
V = set("aeiouyɑɐɒæɛɜəɪɔøœʊʉɨʌɯɤɘɵɞʏ")
def nuclei(t):
    out = []
    for w in t.split():
        cur = ""
        for ch in w:
            if ch in V:
                cur += ch
            elif cur:
                out.append(cur); cur = ""
        if cur:
            out.append(cur)
    return out
def score(r):
    n = nuclei(r.get("text", "")); rep = sum(1 for i in range(1, len(n)) if n[i] == n[i - 1])
    last = r.get("text", "").strip()[-1:] if r.get("text", "").strip() else ""
    return rep + (1 if dur(r) < 3 else 0) + (1 if last in V else 0)
used = {r["filename"] for r in uniform}
tpos = [i for i, r in enumerate(uniform) if r["language"] in TARGET_LANGS]
share = {L: sum(1 for i in tpos if uniform[i]["language"] == L) for L in TARGET_LANGS}
nrep = {L: int(N_REPLACE * share[L] / len(tpos)) for L in TARGET_LANGS}
for L in sorted(TARGET_LANGS, key=lambda L: -(N_REPLACE * share[L] / len(tpos) - nrep[L]))[: N_REPLACE - sum(nrep.values())]:
    nrep[L] += 1
import re, unicodedata
MOD = set("ːˑʰʲʷˤ̃ʼ") 
def phones(t):
    out, cur = [], ""
    for ch in unicodedata.normalize("NFC", t.replace("ˈ", "").replace("ˌ", "")):
        if ch.isspace():
            if cur: out.append(cur)
            cur = ""; continue
        if unicodedata.combining(ch) or ch in MOD or ch == "͡" or (cur.endswith("͡")):
            cur += ch
        else:
            if cur: out.append(cur)
            cur = ch
    if cur: out.append(cur)
    return set(out)
targeted = list(uniform); repl_log = []
for L in TARGET_LANGS:
    cov = collections.Counter(p for r in targeted if r["language"] == L for p in phones(r.get("text", "")))
    pos_all = sorted([i for i in tpos if uniform[i]["language"] == L], key=lambda i: score(uniform[i]))   # least enriched first
    cands = sorted([r for r in by_lang[L] if r["filename"] not in used], key=lambda r: (-score(r), r["filename"]))
    done_L = 0
    for i in pos_all:
        if done_L >= nrep[L]:
            break
        if any(cov[p] <= 1 for p in phones(uniform[i].get("text", ""))):   # sole carrier of a phone: keep (coverage)
            repl_log.append({"pos": i, "language": L, "replaced": False, "reason": "sole carrier of a phone in this language (coverage kept)"}); continue
        c = next((r for r in cands if dbin(r) == dbin(uniform[i]) and r["filename"] not in used), None)
        if c is None:
            repl_log.append({"pos": i, "language": L, "replaced": False, "reason": "no unused row in the duration bin"}); continue
        used.add(c["filename"]); targeted[i] = c; done_L += 1
        for p in phones(uniform[i].get("text", "")): cov[p] -= 1
        for p in phones(c.get("text", "")): cov[p] += 1
        repl_log.append({"pos": i, "language": L, "replaced": True, "out": uniform[i]["filename"], "in": c["filename"],
                         "score_out": score(uniform[i]), "score_in": score(c), "bin": dbin(c), "dur_out": dur(uniform[i]), "dur_in": dur(c)})
n_replaced = sum(1 for x in repl_log if x["replaced"])
# ---------------------------------------------------------------- prompts + audio-hash disjointness
arms = {"uniform": uniform, "targeted": targeted}
target_rows = donor["ta"]["train_target"] + donor["kab"]["train_target"], donor["ta"]["train_twin"] + donor["kab"]["train_twin"]
rep = {"rule": __doc__.split("usage")[0].strip(), "seed": SEED, "n_replaced": n_replaced, "replacements": repl_log,
       "replace_quota": nrep, "replay_quota": base_q, "excluded_eval_names": len(ev_names), "excluded_eval_speakers": len(ev_spk),
       "eval_audio_hashes": len(ev_audio), "arms": {}}
used_rows = {r["filename"] for r in target_rows[0] + target_rows[1]} | {r["filename"] for r in uniform + targeted}
rep_prompt_missing = sorted(f for f in used_rows if not prompt_of.get(f))
clash = []
for f in sorted(used_rows):
    for a in (man[f]["audio"], prompt_of.get(f)):
        if a and Path(a).exists() and sha(a) in ev_audio:
            clash.append([f, a])
rep["audio_hash_clashes"] = clash; rep["replay_pool_hash_excluded"] = hash_excluded; rep["used_rows_without_prompt"] = rep_prompt_missing
for name, rp in arms.items():
    d = out / name; d.mkdir(parents=True)
    roles = {"train_target": target_rows[0], "train_twin": target_rows[1], "train_replay": rp, "train_donor": [],
             "eval_seen_word": [], "eval_novel_word": [], "eval_twin": [], "eval_replay": []}
    plan = {"schema": "upb-acquisition-plan/1", "spec": pkb["spec"], "segmentation": pkb["segmentation"], "seed": SEED,
            "novel_words": sorted(set(pta["novel_words"]) | set(pkb["novel_words"])), "roles": roles,
            "audit": {"derived_from": {"run/ta3/plan.json": sha(S / "run/ta3/plan.json"), "run/kab1c/plan.json": sha(S / "run/kab1c/plan.json")},
                      "construction": __doc__, "arm": name, "base_model": "see PREREG_B30.md (Mixed23 or the fresh (.75,.75) scratch base)"},
            "problems": [], "status": "PASS"}
    (d / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
    (d / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mrows))
    (d / "eval.jsonl").write_text("")
    u = target_rows[0] + target_rows[1] + rp
    (d / "used.jsonl").write_text("".join(json.dumps(man[r["filename"]], ensure_ascii=False) + "\n" for r in u))
    fr = lambda rows: round(sum(dur(r) for r in rows) * 12.5)
    rep["arms"][name] = {"plan_sha256": sha(d / "plan.json"), "unique_rows": len({r["filename"] for r in u}), "replay_unique": len({r["filename"] for r in rp}),
                         "replay_frames": fr(rp), "target_frames": fr(target_rows[0] + target_rows[1]),
                         "replay_languages": dict(sorted(collections.Counter(r["language"] for r in rp).items())),
                         "replay_duration_bins": dict(sorted(collections.Counter(dbin(r) for r in rp).items())),
                         "target_mix": {"ta_target": N_DONOR, "ta_twin": N_DONOR, "kab_target": N_DONOR, "kab_twin": N_DONOR},
                         "replay_enrichment_mean": round(sum(score(r) for r in rp) / len(rp), 4),
                         "replay_enrichment_target_langs": round(sum(score(r) for r in rp if r["language"] in TARGET_LANGS) / max(1, sum(1 for r in rp if r["language"] in TARGET_LANGS)), 4)}
a, b = rep["arms"]["uniform"], rep["arms"]["targeted"]
rep["match"] = {"unique_rows_rel_diff": round(abs(a["unique_rows"] - b["unique_rows"]) / a["unique_rows"], 4),
                "replay_frames_rel_diff": round(abs(a["replay_frames"] - b["replay_frames"]) / a["replay_frames"], 4),
                "languages_identical": a["replay_languages"] == b["replay_languages"],
                "duration_bins_identical": a["replay_duration_bins"] == b["replay_duration_bins"]}
ok = (rep["match"]["unique_rows_rel_diff"] <= .05 and rep["match"]["replay_frames_rel_diff"] <= .05 and rep["match"]["languages_identical"]
      and not clash and n_replaced >= int(.9 * N_REPLACE))
rep["status"] = "PASS" if ok else "FAIL"
(out / "EXPOSURE.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({k: rep[k] for k in ("status", "n_replaced", "replace_quota", "match", "audio_hash_clashes")}, ensure_ascii=False))
print(json.dumps({n: {k: v for k, v in x.items() if k not in ("replay_languages",)} for n, x in rep["arms"].items()}, ensure_ascii=False))
