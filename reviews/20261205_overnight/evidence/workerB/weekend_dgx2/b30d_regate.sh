#!/bin/bash
# B30D Amendment 1 re-gate (CPU; PREREG_B30D_A1.md): real-audio PER for the 600 B30D items (same recogniser), then the gate
# with the relative gross rule (teacher PER - real PER >= .20), every other criterion unchanged (taken from the original
# gate.jsonl features), plan -> weekend/shared/joint_b30d_a1 (new dir), STIT preflight + coverage vs B30M.
# usage: b30d_regate.sh RUN_DIR
RD=$1; S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend_dgx2; SH=$S/weekend/shared; E=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python; mkdir -p $RD; OUTJ=$SH/joint_b30d_a1
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'taxonomy':{'PREFLIGHT_FAILED':'BLOCKED'}.get(sys.argv[1],sys.argv[1]),'note':sys.argv[2]},open(sys.argv[3],'w'),indent=1)" "$1" "$2" "$RD/results.json"; echo "$1: $2"; exit 0; }
[ -e $OUTJ ] && res PREFLIGHT_FAILED "output exists $OUTJ"
R0=$(ls -d $E/worker-runtime/dgx2*/runs/WKD2-B30D-render-2* | sort | tail -1); [ -s $R0/gate.jsonl ] || res PREFLIGHT_FAILED "no original gate"
CTC=$(ls -d $E/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1)
python3 - $R0 $RD <<'PY'
import json, sys
r0, rd = sys.argv[1:]
recs = []
for L in ("ta", "kab"):
    for it in json.load(open(f"{r0}/items_{L}.json"))["items"]:
        recs.append({"condition": "real@" + it["role"], "model": "real", "role": it["role"], "filename": it["filename"], "language": L, "seed": 11,
                     "ipa": it["ipa"], "file": it["audio"], "frames": None, "hit_max_frames": False})
json.dump({"status": "COMPLETE", "records": recs, "references": [], "note": "real recordings of the B30D items (Amendment 1)"}, open(f"{rd}/real_results.json", "w"), ensure_ascii=False)
print("real records", len(recs))
PY
OMP_NUM_THREADS=8 timeout 5400 $S/cpu.sh $S/fable-experiments/bin/score_recognition.py --results $RD/real_results.json --ctc-model-dir $CTC --device cpu --out $RD/real_per.json > $RD/real_recog.log 2>&1
[ -s $RD/real_per.json ] || res INCONCLUSIVE "real-audio recognition failed (real_recog.log)"
python3 - $R0 $RD $SH/joint/targeted $OUTJ <<'PY'
import json, sys, hashlib, collections
from pathlib import Path
r0, rd, J, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
rp = {x["filename"]: x["edits"] / max(1, x["ref_len"]) for x in json.load(open(rd / "real_per.json"))["items"]}
rows = [json.loads(l) for l in open(r0 / "gate.jsonl")]
keep, drop = {}, collections.Counter()
for r in rows:
    why = [w for w in r["drop"] if w != "gross_per"]
    rr = rp.get(r["filename"])
    if r["per"] is not None and rr is not None and r["per"] - rr >= .20: why.append("gross_per_relative")
    if rr is None: why.append("real_per_missing")
    r["real_per"] = rr; r["drop_a1"] = why
    for w in why: drop[w] += 1
    if not why: keep[r["filename"]] = r
(rd / "gate_a1.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
n = len(rows); rate = len(keep) / n
plan = json.load(open(J / "plan.json")); man = [json.loads(l) for l in open(J / "train.jsonl", encoding="utf-8")]
by = {r["filename"]: r for r in man}
own_prompt = {it["filename"]: it["voices"]["host"] for L in ("ta", "kab") for it in json.load(open(r0 / f"items_{L}.json"))["items"]}
S_ = Path.home() / "fable-upb-staging"; E_ = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E_ / "upb-remote"), str(S_ / "fable-experiments")]
from upb_iface.data import assign_prompts
own0 = {r["filename"]: r["prompt_audio"] for r in man if r.get("prompt_audio")}
asg, _ = assign_prompts(man, man, 20261201)
p0 = {r["filename"]: own0.get(r["filename"], r.get("prompt_audio")) for r in asg}
new_man = [{**r, "prompt_audio": p0[r["filename"]]} if p0.get(r["filename"]) else r for r in man]; roles = dict(plan["roles"])
for role in ("train_target", "train_twin"):
    nr = []
    for r in roles[role]:
        k = keep.get(r["filename"])
        if k:
            fn = "dst__" + r["filename"]
            new_man.append({**by[r["filename"]], "filename": fn, "audio": k["wav"], "duration": round(k["dur"], 3), "sample_rate": 24000,
                            "prompt_audio": own_prompt[r["filename"]], "source": f"teacher {'B11' if r['language'] == 'ta' else 'KC'} seed 11 (weekend B30D A1)"})
            nr.append({**r, "filename": fn})
        else:
            nr.append(r)
    roles[role] = nr
out.mkdir(parents=True)
plan2 = {**plan, "roles": roles, "audit": {**plan["audit"], "arm": "b30d_distill_a1", "construction_b30d": "B30M plan; kept target / twin rows -> teacher renderings (B11 ta, KC kab), relative gross rule (Amendment 1); dropped rows stay real; replay identical"}}
(out / "plan.json").write_text(json.dumps(plan2, ensure_ascii=False, indent=1) + "\n")
(out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new_man))
(out / "eval.jsonl").write_text("")
nm = {r["filename"]: r for r in new_man}
used = roles["train_target"] + roles["train_twin"] + roles["train_replay"]
(out / "used.jsonl").write_text("".join(json.dumps(nm[r["filename"]], ensure_ascii=False) + "\n" for r in used))
fr = lambda rs: round(sum(float(nm[r["filename"]].get("duration") or 0) for r in rs) * 12.5)
b_fr = round(sum(float(by[r["filename"]].get("duration") or 0) for role in ("train_target", "train_twin") for r in plan["roles"][role]) * 12.5)
import statistics
ex = {"teacher_rows": len(keep), "rows": n, "keep_rate": round(rate, 4), "drop_reasons": dict(drop), "target_frames_b30m_real": b_fr,
      "target_frames_b30d": fr(roles["train_target"] + roles["train_twin"]), "replay_identical": roles["train_replay"] == plan["roles"]["train_replay"],
      "by_language_kept": dict(collections.Counter(r["language"] for r in keep.values())),
      "median_real_per": {L: round(statistics.median([r["real_per"] for r in rows if r["language"] == L and r["real_per"] is not None]), 3) for L in ("ta", "kab")},
      "median_teacher_per": {L: round(statistics.median([r["per"] for r in rows if r["language"] == L and r["per"] is not None]), 3) for L in ("ta", "kab")},
      "plan_sha256": hashlib.sha256((out / "plan.json").read_bytes()).hexdigest(), "amendment": "PREREG_B30D_A1.md"}
ex["frames_rel_diff"] = round(abs(ex["target_frames_b30d"] - b_fr) / b_fr, 4)
ex["status"] = "PASS" if rate >= .90 and ex["replay_identical"] else "BLOCKED"
(out / "EXPOSURE.json").write_text(json.dumps(ex, ensure_ascii=False, indent=1) + "\n")
print(json.dumps(ex, ensure_ascii=False))
PY
ST=$(python3 -c "import json;print(json.load(open('$OUTJ/EXPOSURE.json'))['status'])" 2>/dev/null || echo MISSING)
[ "$ST" = PASS ] || res BLOCKED "Amendment-1 gate: plan status $ST"
timeout 1800 bash $W/stit_arm_compare.sh $OUTJ $SH/joint/stit_phonemes_targeted.json > $RD/stit.log 2>&1; cat $RD/stit.log
grep -q "stit_preflight: rc=0" $OUTJ/stit_preflight.log || res BLOCKED "STIT preflight not rc 0"
chmod a-w $OUTJ/plan.json $OUTJ/train.jsonl $OUTJ/used.jsonl $OUTJ/EXPOSURE.json
python3 -c "import json;e=json.load(open('$OUTJ/EXPOSURE.json'));c=json.load(open('$OUTJ/STIT_COVERAGE_COMPARE.json'));json.dump({'status':'COMPLETE','keep_rate':e['keep_rate'],'drop_reasons':e['drop_reasons'],'coverage':c['status']},open('$RD/results.json','w'),indent=1)"
cat $RD/results.json; echo JOB_DONE
