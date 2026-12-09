"""Exposure audit of a Kabyle plan: what the trainer is really fed and what the evaluation will generate.
Fed rows = plan roles train_target + train_twin (train_r1.py: target_items; replay rows are other languages).
Planned evaluation items = the first ITEMS rows of each eval role (generate_acquisition.py --max-items, per role).
Token counts per phone from kab_g2p labels: 'unflagged' (usable target / twin tokens) and 'all' (incl. rule-derived
labels such as spirant t / k / ð). Also: the Kabyle training rows NOT fed, by reason, and the thin-target tokens
they carry (input for a variant that raises thin-target exposure).
usage: kab1b_audit.py RUN_DIR ITEMS OUT.json"""
import json, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kab_g2p
run, items = Path(sys.argv[1]), int(sys.argv[2])
plan = json.load(open(run / "plan.json")); spec = plan["spec"]
PH = ["ħ", "ʕ", "tˤ", "ðˤ", "sˤ", "zˤ", "q", "χ", "ʁ", "rˤ", "h", "t", "ð", "s", "z", "k", "d"]
THIN = ["sˤ", "tˤ", "zˤ", "χ"]
def toks(r):
    a, u = collections.Counter(), collections.Counter()
    for sw, fl in zip(r["spelling"].split(), r["ipa_flags"]):
        ph, _ = kab_g2p.word(sw)
        for p, f in zip(ph, fl):
            b = p.replace("ː", "")
            if b in PH:
                a[b] += 1
                if not f or f == "q_voicing": u[b] += 1
    return a, u
def summ(rows):
    a, u = collections.Counter(), collections.Counter()
    for r in rows:
        x, y = toks(r); a.update(x); u.update(y)
    return {"rows": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 3), "speakers": len({r["speaker"] for r in rows}),
            "tokens_unflagged": {p: u[p] for p in PH}, "tokens_all_labels": {p: a[p] for p in PH}}
tr = {json.loads(l)["filename"]: json.loads(l) for l in open(run / "kab_train.jsonl")}
ev = {json.loads(l)["filename"]: json.loads(l) for l in open(run / "kab_eval.jsonl")}
fed = [tr[it["filename"]] for k in ("train_target", "train_twin") for it in plan["roles"][k]]
fed_names = {r["filename"] for r in fed}
out = {"spec": spec, "status": plan["status"], "items_per_role": items,
       "replay_roles_kab_rows": sum(1 for k in ("train_replay", "eval_replay") for it in plan["roles"][k] if it["language"] == "kab"),
       "fed_to_trainer": {"by_role": {k: len(plan["roles"][k]) for k in ("train_target", "train_twin", "train_replay")}, "kab": summ(fed),
                          "replay_rows": len(plan["roles"]["train_replay"])},
       "eval": {}, "eval_filenames": {}}
for k in ("eval_seen_word", "eval_novel_word", "eval_twin", "eval_replay"):
    lst = plan["roles"].get(k, [])
    out["eval_filenames"][k] = {"planned_first_items": [it["filename"] for it in lst[:items]], "all": [it["filename"] for it in lst]}
    if k != "eval_replay":
        out["eval"][k] = {"planned": summ([ev[it["filename"]] for it in lst[:items]]), "role_total_rows": len(lst)}
    else:
        out["eval"][k] = {"planned_rows": len(lst[:items]), "languages": dict(collections.Counter(it["language"] for it in lst[:items]))}
# rows not fed, by reason
sys.path.insert(0, str(Path.home() / "fable-upb-staging/fable-experiments"))
from upb_iface.acqplan import words_with
from upb_iface.ipa import SegmentationConfig
cfg = SegmentationConfig(); novel = set(plan["novel_words"])
reasons = collections.defaultdict(list)
for f, r in tr.items():
    if f in fed_names: continue
    tw = set(words_with(r["ipa"], cfg, spec["target"]))
    if tw & novel: reasons["contains_reserved_novel_target_word"].append(r)
    elif tw or words_with(r["ipa"], cfg, spec["twin"]): reasons["other"].append(r)
    else: reasons["neither_target_nor_twin"].append(r)
out["kab_train_not_fed"] = {k: {"rows": len(v), "hours": round(sum(r["duration"] for r in v) / 3600, 3),
                                "thin_target_tokens_unflagged": {p: summ(v)["tokens_unflagged"][p] for p in THIN}} for k, v in reasons.items()}
json.dump(out, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("status", "replay_roles_kab_rows", "fed_to_trainer", "eval", "kab_train_not_fed")}, ensure_ascii=False)[:6000])
