"""CUM3 plans: cumulative acquisition Tamil -> Kabyle, evaluated on the EXTENDED sets (power follow-up 2026-12-04).
COPY of regression/cumulative2/mk_cum2.py (untouched) with these differences:
  - sources run/ta3_x and run/kab1c_x (training roles byte-identical to run/ta3 and run/kab1c, asserted here);
  - evaluation roles E (identical in the three arms) = a fixed, pre-declared subset of the extended sets that keeps the
    deciding cells and fits the ~5 GPU-h budget:
      Tamil: every original Tamil item (190) + the new short (50) and length-matched long (30) items (the 70
             long_other_speaker items are left out);
      Kabyle: the original first-120 items per role (= the K1/K2/KC items) + every other h-bearing item of the extended
             set (36 planned + 240 new: the h|ħ cell);
      replay: the original first-120 replay items (continuation prompts).
    Limitation: the ðˤ|ð medial cell of the cumulative arms keeps the original n (130 item-seeds).
  - arms identical to CUM2 (seqR with the same 700 Tamil rehearsal rows / seqN / joint); the Kabyle recipe (K2 balanced
    or KC contrastive) is a TRAINER choice in cum3_jobs.sh, the data (run/kab1c) is the same for both.
  - output run/cum_tk3 (run/cum_tk, run/cum_tk2 untouched).
Prompt identity: the union manifest adds no same-(language, speaker) rows across the two sources (replay rows are the
same rows in both), so assign_prompts gives every item the prompt it had in PX-kab-eval / PX-ta-eval.
usage: mk_cum3.py   (paths fixed)"""
import collections, hashlib, json, random
from pathlib import Path

S = Path.home() / "fable-upb-staging"; O = S / "run/cum_tk3"
TA, KB = S / "run/ta3_x", S / "run/kab1c_x"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rd = lambda p: [json.loads(l) for l in open(p)]
pta, pkb = json.load(open(TA / "plan.json")), json.load(open(KB / "plan.json"))
pta0, pkb0 = json.load(open(S / "run/ta3/plan.json")), json.load(open(S / "run/kab1c/plan.json"))
assert pta["status"] == pkb["status"] == "PASS" and pta["schema"] == pkb["schema"] == "upb-acquisition-plan/1"
assert pta["segmentation"] == pkb["segmentation"], "segmentation differs"
for a, b in ((pta, pta0), (pkb, pkb0)):
    for k in b["roles"]:
        if not k.startswith("eval"): assert a["roles"][k] == b["roles"][k], f"training role {k} differs from the source plan"
rta, rkb = pta["roles"], pkb["roles"]

def union(*lists):
    out, seen = [], {}
    for rows in lists:
        for r in rows:
            if r["filename"] in seen:
                assert seen[r["filename"]] == r, f"conflicting duplicate {r['filename']}"
                continue
            seen[r["filename"]] = r; out.append(r)
    return out
ev_ta, ev_kb = rd(TA / "eval.jsonl"), rd(KB / "eval.jsonl")
eval_rows = union(ev_ta, [r for r in ev_kb if r["language"] == "kab"], [r for r in ev_kb if r["language"] not in ("kab", "ta")])
spk_lang = collections.defaultdict(set)
for r in ev_ta: spk_lang[(r["language"], r["speaker"])].add("ta3_x")
for r in ev_kb: spk_lang[(r["language"], r["speaker"])].add("kab1c_x")
mixed = [k for k, v in spk_lang.items() if len(v) > 1 and k[0] in ("ta", "kab")]
assert not mixed, f"speaker in both manifests (prompt pools would change): {mixed[:3]}"
tr_kb = rd(KB / "train.jsonl"); tr_ta = [r for r in rd(TA / "train.jsonl") if r["language"] == "ta"]
train_union = union(tr_kb, tr_ta)
man_kb = {r["filename"]: r for r in ev_kb}

def strip(it):
    return {k: v for k, v in it.items() if k not in ("phone_index", "true_symbol")}
def hb(it): return "h" in man_kb[it["filename"]]["ipa"].replace("ħ", "")
def ta_keep(it): return (not it.get("px_new")) or it.get("px_class") in ("short", "long")
def kb_keep(k, i, it): return i < 120 or hb(it)
E = {k: [strip(x) for x in rta[k] if ta_keep(x)] + [x for i, x in enumerate(rkb[k]) if kb_keep(k, i, x)]
     for k in ("eval_seen_word", "eval_twin", "eval_novel_word")}
E["eval_replay"] = rkb["eval_replay"][:120]
assert all(x["language"] not in ("ta", "kab") for x in E["eval_replay"])
assert rkb["eval_replay"][:120] == json.load(open(S / "run/kab1c/plan.json"))["roles"]["eval_replay"][:120]

rng = random.Random(20261204)
ta_pool = rta["train_target"] + rta["train_twin"]
reh = sorted(rng.sample(range(len(ta_pool)), 700)); rehearsal = [{k: ta_pool[i][k] for k in ("filename", "language", "speaker", "text")} for i in reh]
c2 = json.load(open(S / "run/cum_tk2/seqR/plan.json"))["roles"]["train_replay"]
assert [x for x in c2 if x["language"] == "ta"] == rehearsal, "rehearsal rows differ from CUM2"
ARMS = {
 "seqR": {"train_target": rkb["train_target"], "train_twin": rkb["train_twin"], "train_replay": rkb["train_replay"] + rehearsal,
          "manifest": train_union, "base": "Mixed23 + Tamil adapter (merged)", "rehearsal_rows": len(rehearsal)},
 "seqN": {"train_target": rkb["train_target"], "train_twin": rkb["train_twin"], "train_replay": rkb["train_replay"],
          "manifest": tr_kb, "base": "Mixed23 + Tamil adapter (merged)", "rehearsal_rows": 0},
 "joint": {"train_target": rta["train_target"] * 2 + rkb["train_target"], "train_twin": rta["train_twin"] * 2 + rkb["train_twin"],
           "train_replay": rkb["train_replay"], "manifest": train_union, "base": "Mixed23", "rehearsal_rows": 0},
}
summary = {}
eval_names = {x["filename"] for v in E.values() for x in v}
eval_spk = {(x["language"], x["speaker"].split("#")[0]) for k in ("eval_seen_word", "eval_twin", "eval_novel_word") for x in E[k]}
for arm, a in ARMS.items():
    d = O / arm; d.mkdir(parents=True, exist_ok=True)
    roles = {"train_target": a["train_target"], "train_twin": a["train_twin"], "train_replay": a["train_replay"], "train_donor": [], **E}
    tn = {x["filename"] for k in ("train_target", "train_twin", "train_replay") for x in roles[k]}
    assert not (tn & eval_names), f"{arm}: eval rows in training {sorted(tn & eval_names)[:3]}"
    tspk = {(x["language"], x["speaker"]) for k in ("train_target", "train_twin") for x in roles[k]}
    assert not (tspk & eval_spk), f"{arm}: eval speakers in training target/twin {sorted(tspk & eval_spk)[:3]}"
    mn = {r["filename"] for r in a["manifest"]}; en = {r["filename"] for r in eval_rows}
    miss_t = sorted(tn - mn); miss_e = sorted(eval_names - en)
    assert not miss_t and not miss_e, f"{arm}: missing rows train {miss_t[:3]} eval {miss_e[:3]}"
    rep_l = collections.Counter(x["language"] for x in roles["train_replay"])
    assert rep_l.get("kab", 0) == 0 and rep_l.get("ta", 0) == a["rehearsal_rows"], rep_l
    c2p = json.load(open(S / f"run/cum_tk2/{arm}/plan.json"))
    for k in ("train_target", "train_twin", "train_replay"):
        assert roles[k] == c2p["roles"][k], f"{arm}: {k} differs from CUM2"
    plan = {"schema": "upb-acquisition-plan/1", "spec": pkb["spec"], "segmentation": pkb["segmentation"], "seed": pkb["seed"],
            "novel_words": sorted(set(pta["novel_words"]) | set(pkb["novel_words"])), "roles": roles,
            "audit": {"derived_from": {"run/ta3_x/plan.json": sha(TA / "plan.json"), "run/kab1c_x/plan.json": sha(KB / "plan.json")},
                      "construction": __doc__, "arm": arm, "base_model": a["base"],
                      "rows": {k: len(v) for k, v in roles.items()}, "replay_languages": dict(sorted(rep_l.items())),
                      "target_languages": dict(collections.Counter(x["language"] for x in roles["train_target"] + roles["train_twin"])),
                      "eval_languages": dict(collections.Counter(x["language"] for k, v in E.items() for x in v)),
                      "checks": ["segmentation identical", "training roles identical to run/cum_tk2 (CUM2)", "no eval filename in training roles",
                                 "no eval speaker in training target/twin", "every role row present in the manifests",
                                 "replay: no kab rows; ta rows only as rehearsal", "no speaker in both source eval manifests"]},
            "problems": [], "status": "PASS"}
    (d / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
    (d / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in a["manifest"]))
    (d / "eval.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_rows))
    summary[arm] = {"plan_sha256": sha(d / "plan.json"), **plan["audit"]["rows"], "replay_languages_ta": rep_l.get("ta", 0),
                    "eval_languages": plan["audit"]["eval_languages"], "train_manifest_rows": len(a["manifest"])}
json.dump(summary, open(O / "build_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
