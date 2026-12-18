import hashlib, json, os
from collections import defaultdict
from pathlib import Path
H=Path.home()
def select_prompt(row):
    audio=os.path.realpath(str(row["audio"])); prompt=row.get("prompt_audio")
    if not prompt: return None,"no_prompt_audio"
    if os.path.realpath(str(prompt))==audio: return None,"prompt_is_target_recording"
    split=row.get("split") or {}
    if row.get("self_prompt") and split:
        ps,ts=split.get("prompt_s"),split.get("target_start_s")
        if ps is None or ts is None or float(ts)<float(ps): return None,"self_prompt_overlaps_target"
        return str(prompt),"self_split"
    if row.get("prompt_ipa") is not None and str(row["prompt_ipa"]).strip()==str(row["ipa"]).strip(): return None,"prompt_shares_target_text"
    return str(prompt),"explicit_independent"
def assign(rows,pool):
    by=defaultdict(list)
    for r in pool: by[(str(r["language"]),str(r["speaker"]))].append(r)
    kept=[]
    for r in rows:
        p,pol=select_prompt(r)
        if p is None and pol=="no_prompt_audio":
            audio=os.path.realpath(str(r["audio"]))
            mates=sorted((m for m in by[(str(r["language"]),str(r["speaker"]))] if os.path.realpath(str(m["audio"]))!=audio and str(m["ipa"]).strip()!=str(r["ipa"]).strip()),key=lambda m:m["filename"])
            if mates:
                d=int(hashlib.sha256(str(r["filename"]).encode()).hexdigest(),16); p,pol=str(mates[d%len(mates)]["audio"]),"speaker_mate"
            else: pol="no_independent_mate"
        if p is None: continue
        kept.append({**r,"prompt_audio":p,"prompt_policy":pol})
    return kept
def choose(rows):
    by=defaultdict(list)
    for r in rows:
        d=r.get("duration")
        if d is not None and not (1.5<=float(d)<=14.0): continue
        by[str(r["language"])].append(r)
    out=[]
    for lg in sorted(by):
        out.extend(sorted(by[lg],key=lambda r:hashlib.sha256(str(r["filename"]).encode()).hexdigest())[:12])
    return out
raw=[json.loads(x) for x in (H/"fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl").read_text().splitlines() if x.strip()]
chosen=choose(raw)
base=[json.loads(x) for x in (H/"upb-runtime/exp/nc1/SEQSTEP3TRIM2-S11PV500-EMA/gen_pv/eval_manifest.jsonl").read_text().splitlines() if x.strip()]
for label,pool in (("pool202",raw),("pool94filtered",chosen)):
    sim=assign(chosen,pool)
    bm={r["filename"]:(r["prompt_audio"],r["prompt_policy"]) for r in base}
    diffs=[(r["filename"],r["language"],bm.get(r["filename"]), (r["prompt_audio"],r["prompt_policy"])) for r in sim if bm.get(r["filename"])!=(r["prompt_audio"],r["prompt_policy"])]
    print(label,"n_sim",len(sim),"prompt_diffs_vs_baseline",len(diffs))
    for d in diffs: print("  DIFF",d)
    from collections import Counter
    print(label,"policies",Counter(r["prompt_policy"] for r in sim))
