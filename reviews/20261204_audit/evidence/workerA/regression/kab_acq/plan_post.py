"""Post-process a plan_acquisition.py plan so that NO acquisition-language row is in a replay role (as was done
for the Tamil plan, audit key replay_tamil_rows_removed). The planner puts acquisition-language rows that contain
neither target nor twin into the replay pool; here they are removed from train_replay and eval_replay, the counts
are recorded, and the planner's minimum-row checks are re-applied (status stays PASS only if they still hold).
Also records, for the rows the trainer will really use (train_target + train_twin), the token counts of every
Kabyle target phone (unflagged labels only), since only those rows reach the adapter.
usage: plan_post.py PLAN.json KAB_TRAIN.jsonl OUT_PLAN.json"""
import json, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kab_g2p
p = json.load(open(sys.argv[1])); langs = set(p["spec"]["languages"])
rm = {}
for k in ("train_replay", "eval_replay"):
    before = len(p["roles"][k]); p["roles"][k] = [it for it in p["roles"][k] if it["language"] not in langs]
    rm[k] = before - len(p["roles"][k])
p["audit"]["replay_target_language_rows_removed"] = rm
p["audit"]["rows"] = {k: len(v) for k, v in sorted(p["roles"].items())}
p["audit"]["replay_languages"] = dict(collections.Counter(it["language"] for it in p["roles"]["train_replay"]))
prob = [x for x in p["problems"] if not x.startswith(("train_replay", "eval_replay"))]
for k, need in (("train_replay", 50), ("eval_replay", 20)):
    if len(p["roles"][k]) < need: prob.append(f"{k} has {len(p['roles'][k])} rows (need {need})")
p["problems"] = prob; p["status"] = "BLOCKED" if prob else "PASS"
rows = {json.loads(l)["filename"]: json.loads(l) for l in open(sys.argv[2])}
used = {it["filename"] for k in ("train_target", "train_twin") for it in p["roles"][k]}
c = collections.Counter(); spk = set(); sec = 0.0
for f in used:
    r = rows[f]; spk.add(r["speaker"]); sec += r["duration"]
    for sw, fl in zip(r["spelling"].split(), r["ipa_flags"]):
        ph, _ = kab_g2p.word(sw)
        for x, g in zip(ph, fl):
            if kab_g2p.is_target(x, g) or x.replace("ː", "") in ("h", "ʁ", "rˤ"): c[x.replace("ː", "")] += 1
p["audit"]["kab_rows_used_by_trainer"] = {"rows": len(used), "hours": round(sec / 3600, 2), "speakers": len(spk),
                                          "unflagged_target_tokens": dict(c.most_common())}
json.dump(p, open(sys.argv[3], "w"), ensure_ascii=False, indent=2)
print(json.dumps({"status": p["status"], "problems": p["problems"], "removed": rm, "rows": p["audit"]["rows"],
                  "used": p["audit"]["kab_rows_used_by_trainer"]}, ensure_ascii=False, indent=1))
