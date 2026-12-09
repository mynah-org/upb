"""EXPLORATORY (detector NOT_VALID under RULE §3): v2 effective-speech ratio on replay rows, computed exactly as
adapt_gate_v2.paired_eff would, for every re-read model. Not a verdict. usage: descr.py"""
import json, random, collections
R = "/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs"
L = [("PX-kab-eval-20261204T084213Z","kab","t4000 k2c4000"),("KC-kab1c-twin-eval-20261204T065758Z","kab","t4000 t1500 k2c4000"),
     ("K2-kab1c-eval-20261204T052604Z","kab","c4000"),("K1-kab1b-eval-2-20261204T022144Z","kab","lora4000 replay4000 table4000"),
     ("PX-k1-eval-20261204T101617Z","kab","lora4000"),("PX-ta-eval-20261204T105611Z","ta","lora4000 lora4000eh"),
     ("B11-ta3-eval-20261204T034926Z","ta","lora4000 lora2500 lora1500"),("B9-ta3-eval-20261203T221345Z","ta","lora1500 replay1500 lora500")]
def boot(d, reps=2000, seed=7):
    items = [i for i in d if d[i]]; rng = random.Random(seed)
    f = lambda its: sum(sum(d[i]) for i in its) / max(1, sum(len(d[i]) for i in its))
    bs = sorted(f([items[rng.randrange(len(items))] for _ in items]) for _ in range(reps))
    return round(f(items), 4), round(bs[int(.025 * reps)], 4), round(bs[int(.975 * reps) - 1], 4), len(items)
out = {}
for ev, kind, models in L:
    B = {(r["system"], r["item"]): r for r in map(json.loads, open(f"{ev}/bounds.jsonl"))}
    res = json.load(open(f"{R}/{ev}/gen/results.json"))
    lang = {(x["role"], x["filename"]): x["language"] for x in res["records"]}
    for m in models.split():
        d, t = collections.defaultdict(list), collections.defaultdict(list)
        for (sysm, it), v in B.items():
            if sysm != m or not it.startswith("eval_replay/"): continue
            fn = it.split("/", 1)[1].rsplit("#s", 1)[0]
            if lang[("eval_replay", fn)] == kind: continue
            b = B.get(("base", it))
            if not b: continue
            t[fn].append(v["frames"] / b["frames"] - 1)
            if not b["speech_found"] or b["effective_speech_s_est"] < 0.3: continue
            d[fn].append(-1.0 if not v["speech_found"] else v["effective_speech_s_est"] / b["effective_speech_s_est"] - 1)
        e, tt = boot(d), boot(t)
        out[f"{ev}|{m}"] = {"eff_ratio": e, "total_frames_ratio": tt}
        print(f"{ev[:22]:22s} {m:11s} effective {e[0]:+.3f} [{e[1]:+.3f},{e[2]:+.3f}] n {e[3]}   total frames {tt[0]:+.3f} [{tt[1]:+.3f},{tt[2]:+.3f}]")
json.dump(out, open("descr_eff_ratio.json", "w"), indent=1)
