#!/usr/bin/env python3
"""Item selection for the Tamil early-stop test (CPU, read-only inputs). Writes items.json:
  failing  : every (role, filename) empty (no recognised phone) under lora1500 / lora2500 / lora4000 in B9 or B11
             evaluations (lora500 / replay1500-only failures are added as 'failing_other' for description only)
  short_ctl: every other Tamil item with <= 16 reference phones (the length class of the failures)
  long_ctl : 24 Tamil items with > 16 phones, seeded draw stratified by role
  replay_ctl: 24 non-Tamil eval_replay items, seeded draw
Both seeds (11, 12) for every item. Selection seed 20261204."""
import collections, json, random, sys
from pathlib import Path

R = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx2/runs"
EV = {"B9": R / "B9-ta3-eval-20261203T221345Z/gen", "B11": R / "B11-ta3-eval-20261204T034926Z/gen"}
CAND = {"lora1500", "lora2500", "lora4000"}
recs, refl = {}, {}
fail, fail_other = set(), set()
for ev, G in EV.items():
    res = json.load(open(G / "results.json")); per = json.load(open(G / "per.json"))
    P = {(x["condition"].split("@")[0], x["condition"].split("@")[1], x["filename"], x["seed"]): x for x in per["items"]}
    for x in res["records"]:
        h = P[(x["model"], x["role"], x["filename"], x["seed"])]
        k = (x["role"], x["filename"])
        recs[k] = {"role": x["role"], "filename": x["filename"], "language": x["language"], "speaker": x["speaker"]}
        refl[k] = len(h["ref"])
        if len(h["hyp"]) == 0:
            (fail if x["model"] in CAND else fail_other).add(k)
rng = random.Random(20261204)
keys = sorted(recs)
short = [k for k in keys if recs[k]["language"] == "ta" and refl[k] <= 16 and k not in fail]
long_by_role = collections.defaultdict(list)
for k in keys:
    if recs[k]["language"] == "ta" and refl[k] > 16 and k not in fail:
        long_by_role[k[0]].append(k)
long_ctl = []
roles = sorted(long_by_role)
per_role = {r: max(1, round(24 * len(long_by_role[r]) / sum(len(v) for v in long_by_role.values()))) for r in roles}
for r in roles:
    long_ctl += rng.sample(long_by_role[r], min(per_role[r], len(long_by_role[r])))
replay = rng.sample([k for k in keys if recs[k]["language"] != "ta" and k[0] == "eval_replay"], 24)
out = []
for group, ks in (("failing", sorted(fail)), ("short_ctl", short), ("long_ctl", long_ctl[:24]), ("replay_ctl", replay)):
    for k in ks:
        out.append({**recs[k], "group": group, "ref_phones": refl[k], "also_failing_other": k in fail_other})
json.dump({"selection_seed": 20261204, "seeds": [11, 12], "items": out}, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
print(collections.Counter(i["group"] for i in out), "failing_other only (not selected as failing):",
      len(fail_other - fail))
