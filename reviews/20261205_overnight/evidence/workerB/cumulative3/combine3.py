"""CUM3 COPY of regression/cumulative2/combine2.py (untouched). CUM3 sources (fixed by run/cum_tk3/selection.json, env
CUM3_SELECTION): base = Mixed23 from the joint run if present, else Tamil items from PX-ta-eval and Kabyle + replay items from
PX-kab-eval; ta_orig = the Tamil checkpoint selected on the extended gate (lora4000 or lora4000eh) from PX-ta-eval, Tamil
items; kab_orig = the selected Kabyle checkpoint (t4000 or k2c4000) from PX-kab-eval, non-Tamil items; ARM from the arm run.
Parity: Mixed23 joint run vs PX runs; merged B11 (base of a sequential arm run) vs delta-applied B11 (PX-ta-eval lora4000).
----- CUM2 docstring -----
CUM2 COPY of regression/cumulative/combine.py (original untouched): plans from run/cum_tk2, selection from
run/cum_tk2/selection.json (env CUM2_SELECTION), kab_orig = the K2 Kabyle-only checkpoint c4000 from K2-kab1c-eval (the
h-balanced acquisition that passed AGK3), base for Kabyle / replay rows from K2-kab1c-eval, arm runs CUM2-*-eval.
----- original docstring -----
Cumulative arm readout: assemble ONE evaluation directory (results.json + per.json in the score_recognition format)
from existing generations, so that the full gate and the probes compare every model on identical (role, filename, seed).
No generation, no recognition: records and recogniser transcripts are copied, conditions renamed, aggregates recomputed
with the scorer's own functions (summarise, paired_bootstrap_delta).

Models (each from the run that generated it; generation is bit-deterministic given model, prompt, text and seed, and the
prompt choice depends only on (seed, filename) and the same-speaker mates, which are identical in the cumulative manifest):
  base     immutable Mixed23: the cumulative joint run's own base if it exists, else Tamil items from B11-ta3-eval (base)
           and Kabyle + replay items from K1-kab1b-eval-2 (base)
  ta_orig  the ORIGINAL Tamil acquisition checkpoint (selected by AGTA-select-fullgate): base of a sequential arm run
           (merged copy); for the joint arm, from the seqR / seqN run if present
  kab_orig the ORIGINAL Kabyle acquisition checkpoint (K1-kab1b lora4000), Kabyle + replay items, from K1-kab1b-eval-2
  ARM      the arm's adapter
Parity check written to the output: where two sources contain the same model on the same item (Mixed23 in the joint run
vs the earlier runs; ta_orig merged vs ta_orig delta-applied in B11-ta3-eval), the share of identical transcripts.
usage: combine.py ARM ARM_EVAL_RUN_DIR OUT_DIR"""
import glob, json, os, sys
from collections import defaultdict
from pathlib import Path
S = Path.home() / "fable-upb-staging"; sys.path[:0] = [str(S / "fable-experiments"), str(S / "fable-experiments/bin")]
from score_recognition import summarise  # noqa: E402
from upb_iface.metrics import paired_bootstrap_delta  # noqa: E402

ARM, RUN, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
RUNS = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx2/runs"
latest = lambda qid: (sorted(glob.glob(str(RUNS / f"{qid}-2*"))) or [None])[-1]
sel = json.load(open(os.environ.get("CUM3_SELECTION", S / "run/cum_tk3/selection.json")))
plan = json.load(open(S / f"run/cum_tk3/{ARM}/plan.json"))
E = {(role, it["filename"]) for role in ("eval_seen_word", "eval_twin", "eval_novel_word", "eval_replay") for it in plan["roles"][role]}

def load(run_dir):
    g = Path(run_dir) / "gen"
    return json.load(open(g / "results.json")), json.load(open(g / "per.json")), g

src = {"arm": load(RUN)}
for k, q in (("b11", "PX-ta-eval"), ("k2", "PX-kab-eval"), ("joint", "CUM3-joint-eval"), ("seqR", "CUM3-seqR-eval"), ("seqN", "CUM3-seqN-eval")):
    d = sel["px_ta_eval"] if k == "b11" else (sel["px_kab_eval"] if k == "k2" else latest(q))
    if d and os.path.exists(Path(d) / "gen/per.json") and Path(d) != RUN:
        src[k] = load(d)
ta_sel = sel["ta_model"]  # lora4000 or lora4000eh, in PX-ta-eval

plan_take = []  # (new model name, source key, source model name, predicate on (role, language))
is_ta = lambda role, lang: lang == "ta"; not_ta = lambda role, lang: lang != "ta"; anyrow = lambda role, lang: True
if ARM == "joint":
    plan_take += [("base", "arm", "base", anyrow)]
else:
    plan_take += [("base", "joint", "base", anyrow)] if "joint" in src else [("base", "b11", "base", is_ta), ("base", "k2", "base", not_ta)]
plan_take += [("ta_orig", "b11", ta_sel, is_ta)]  # CUM3: always the gated original (delta-applied; + refitted head if selected)
plan_take += [("kab_orig", "k2", sel["kab_model"], not_ta), (ARM, "arm", ARM, anyrow)]

records, items, refs, used, seen = [], [], {}, [], set()
for new, sk, sm, pred in plan_take:
    if sk not in src:
        used.append({"model": new, "source": sk, "status": "MISSING"}); continue
    res, per, g = src[sk]
    P = {(x["condition"], x["filename"], x["seed"]): x for x in per["items"]}
    n = 0
    for r in res["records"]:
        if r["model"] != sm or (r["role"], r["filename"]) not in E or not pred(r["role"], r["language"]):
            continue
        key = (new, r["role"], r["filename"], r["seed"])
        if key in seen:
            continue
        h = P.get((r["condition"], r["filename"], r["seed"]))
        if h is None:
            continue
        seen.add(key); n += 1
        records.append({**r, "model": new, "condition": f"{new}@{r['role']}", "file": str(g / r["file"]), "source_run": str(g.parent)})
        items.append({**h, "condition": f"{new}@{r['role']}"})
    for ref in res.get("references", []):
        refs.setdefault(ref["filename"], ref)
    used.append({"model": new, "source": str(g.parent), "source_model": sm, "records": n})

# parity checks (identical transcripts where two sources have the same model on the same item)
def hyps(sk, sm, pred):
    if sk not in src: return {}
    res, per, _ = src[sk]
    lang = {(r["filename"]): r["language"] for r in res["records"]}
    return {(x["condition"].split("@")[1], x["filename"], x["seed"]): x["hyp"] for x in per["items"]
            if x["condition"].split("@")[0] == sm and pred(x["condition"].split("@")[1], lang.get(x["filename"], ""))}
parity = {}
for name, a_, b_ in (("Mixed23 joint-run vs B11/K2 runs", ("joint" if ARM != "joint" else "arm", "base", anyrow), None),
                     ("B11 merged (sequential-arm base) vs delta-applied (PX-ta-eval lora4000)", ("arm" if ARM in ("seqR", "seqN") else ("seqR" if "seqR" in src else "seqN"), "base", is_ta), ("b11", "lora4000", is_ta))):
    A = hyps(*a_)
    B = {**hyps("b11", "base", is_ta), **hyps("k2", "base", not_ta)} if b_ is None else hyps(*b_)
    k = set(A) & set(B)
    parity[name] = {"pairs": len(k), "identical_transcripts": round(sum(A[i] == B[i] for i in k) / len(k), 4) if k else None}

# aggregates as score_recognition.py does
arm_per = src["arm"][1]
valid = arm_per.get("valid_languages", {})
groups = defaultdict(list)
for s in items: groups[(s["condition"], s["language"])].append(s)
table = {}
for (cond, lang), its in sorted(groups.items()):
    e = summarise([(s["ref"], s["hyp"]) for s in its]); e["hit_max_frames_rate"] = sum(bool(s["hit_max_frames"]) for s in its) / len(its)
    e["valid"] = valid.get(lang, False); table[f"{cond}|{lang}"] = e
index = {(s["condition"], s["filename"], s["seed"]): s["edits"] / max(1, s["ref_len"]) for s in items}
deltas = {}
for cond in sorted({s["condition"] for s in items}):
    m, role = cond.split("@", 1); ref = f"base@{role}"
    if m == "base": continue
    a, b = [], []
    for (c, fn, seed), v in index.items():
        if c == cond and (ref, fn, seed) in index: a.append(v); b.append(index[(ref, fn, seed)])
    if a: deltas[f"per: {cond} - {ref}"] = paired_bootstrap_delta(a, b)
(OUT / "gen").mkdir(parents=True, exist_ok=True)
res0 = src["arm"][0]
json.dump({**{k: res0[k] for k in ("status", "schema", "effective_config", "serving_defaults", "seeds") if k in res0},
           "models": {u["model"]: u for u in used}, "references": list(refs.values()), "records": records, "combined_from": used},
          open(OUT / "gen/results.json", "w"), ensure_ascii=False, indent=1)
json.dump({"status": arm_per.get("status"), "recogniser": arm_per.get("recogniser"), "real_speech_floor": arm_per.get("real_speech_floor"),
           "real_speech_contrast": arm_per.get("real_speech_contrast"), "max_real_per": arm_per.get("max_real_per"), "valid_languages": valid,
           "by_condition_language": table, "paired_per_delta": deltas, "effective_config": arm_per.get("effective_config"),
           "source": "combined (regression/cumulative3/combine3.py)", "items": items}, open(OUT / "gen/per.json", "w"), ensure_ascii=False, indent=1)
json.dump({"arm": ARM, "sources": used, "parity": parity}, open(OUT / "combine.json", "w"), indent=1)
print(json.dumps({"sources": used, "parity": parity}, indent=1))
