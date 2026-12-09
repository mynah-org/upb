import json, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(S / "fable-experiments")]
from upb_iface.data import assign_prompts
J, rd = Path(sys.argv[1]), Path(sys.argv[2])
plan = json.load(open(J / "plan.json")); man = {}
for l in open(J / "train.jsonl", encoding="utf-8"):
    r = json.loads(l); man.setdefault(r["filename"], r)
mrows = list(man.values()); own = {r["filename"]: r["prompt_audio"] for r in mrows if r.get("prompt_audio")}
assigned, _ = assign_prompts(mrows, mrows, 20261201)
prompt_of = {r["filename"]: own.get(r["filename"], r.get("prompt_audio")) for r in assigned}
for L in ("ta", "kab"):
    its = []
    for role in ("train_target", "train_twin"):
        for r in plan["roles"][role]:
            if r["language"] != L: continue
            fn = r["filename"]
            its.append({"id": "dst__" + fn, "filename": fn, "role": "distill_" + role.split("_")[1], "language": L, "speaker": r["speaker"], "ipa": r["text"],
                        "audio": man[fn]["audio"], "voices": {"host": prompt_of[fn]}})
    json.dump({"schema": "cmerge-items/1+distill", "items": its}, open(rd / f"items_{L}.json", "w"), ensure_ascii=False, indent=1)
    print(L, len(its))
