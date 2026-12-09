#!/bin/bash
# B30D step 1 (PREREG_B30D.md): sequence-level distillation data. Renders the specialist teachers on the B30M plan's target
# texts (weekend/shared/joint/targeted: 300 Tamil rows -> B11, 300 Kabyle rows -> KC) with the trainer's own prompt for each
# row (assign_prompts, seed 20261201; manifest prompts win), seed 11, stock serving settings (wk_gen.py); recognition; then
# the preregistered integrity gate per teacher clip (drop if: empty / <= 3 frames / cap; vowel-run excess >= 4 or
# (loop >= .75 and stationarity >= .30) [repetition_check, UNCALIBRATED cues used as a conservative filter]; teacher / real
# active-speech ratio outside [.70, 1.30]; teacher PER >= .50; teacher clip > 20 s); builds weekend/shared/joint_b30d/{plan.json,train.jsonl,
# used.jsonl,EXPOSURE.json} = the B30M plan with every KEPT target / twin row replaced by its teacher rendering (audio =
# teacher wav, same text / speaker / prompt; filename dst__<orig>) and DROPPED rows kept as the original real rows (matched
# row count; the realised teacher share is reported), replay identical; STIT preflight + coverage vs B30M.
# Status BLOCKED if the teacher keep rate is < 90 %. usage: b30d_render.sh RUN_DIR
set +e
RD=$1; SLOT=B30D; JOB=B30D-render; NEED=25
source /home/gabriele/fable-upb-staging/regression/weekend_dgx2/wk_head.sh
mkdir -p $RD; G=$WK/wk_gen.py; OUTJ=$SH/joint_b30d
[ -e $OUTJ ] && res PREFLIGHT_FAILED "output exists $OUTJ"
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
(cd $SH/joint && sha256sum -c --quiet SHA256SUMS) || res PREFLIGHT_FAILED "B30M plan changed"
sha256sum $G $WK/PREREG_B30D.md $0 > $RD/code_sha256.txt
timeout 1200 $S/cpu.sh - $SH/joint/targeted $RD <<'PY' > $RD/items.log 2>&1 || res PREFLIGHT_FAILED "teacher item build failed"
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
PY
cat $RD/items.log
$PY $G $RD/items_ta.json $RD/teach_ta cuda --system ta_orig=$TA --cond host --seed 11 > $RD/teach_ta.log 2>&1
$PY $G $RD/items_kab.json $RD/teach_kab cuda --system kab_orig=$KAB --cond host --seed 11 > $RD/teach_kab.log 2>&1
for L in ta kab; do grep -q '^DONE' $RD/teach_$L.log || res INCONCLUSIVE "teacher generation $L failed"
  $PY $X/bin/score_recognition.py --results $RD/teach_$L/results.json --ctc-model-dir $CTC --device cuda --out $RD/teach_$L/per.json > $RD/recog_$L.log 2>&1; done
# gate + plan (CPU inside the job, a few minutes)
timeout 1800 $S/cpu.sh - $RD $SH/joint/targeted $OUTJ <<'PY' > $RD/gate.log 2>&1 || res INCONCLUSIVE "gate / plan build failed"
import json, sys, hashlib, collections
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path.home() / "stit-integration/examples/experimental")); import repetition_check as RC
rd, J, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
def active(x, sr):
    hop = int(.02 * sr)
    if len(x) < hop: return 0.0
    fr = x[: len(x) // hop * hop].reshape(-1, hop); db = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
    return float((db > db.max() - 35).sum() * .02)
keep, drop, rows = {}, collections.Counter(), []
real = {it["filename"]: it["audio"] for L in ("ta", "kab") for it in json.load(open(rd / f"items_{L}.json"))["items"]}
for L in ("ta", "kab"):
    res = json.load(open(rd / f"teach_{L}/results.json")); per = json.load(open(rd / f"teach_{L}/per.json"))
    P = {(x["filename"], x["seed"]): x for x in per["items"]}
    for r in res["records"]:
        x, sr = sf.read(rd / f"teach_{L}" / r["file"], dtype="float64"); x = x.reshape(-1)
        y, sr2 = sf.read(real[r["filename"]], dtype="float64", always_2d=True); y = y.mean(1)
        h = P.get((r["filename"], r["seed"])) or {}; hyp, ref = h.get("hyp") or [], h.get("ref") or []
        per_ = h["edits"] / h["ref_len"] if h.get("ref_len") else None
        lo = RC.acoustic_loops(x, sr) if len(x) > .4 * sr else {}
        vrx = RC.phone_repeats(hyp, ref)["vowel_run_excess"] if hyp and ref else 0
        a_t, a_r = active(x, sr), active(y, sr2)
        why = []
        if r["frames"] <= 3 or not hyp: why.append("empty")
        if r["hit_max_frames"]: why.append("cap")
        if vrx >= 4 or ((lo.get("loop_score") or 0) >= .75 and (lo.get("stationary_share") or 0) >= .30): why.append("repetition")
        ratio = a_t / a_r if a_r else None
        if ratio is None or not (.70 <= ratio <= 1.30): why.append("duration_ratio")
        if per_ is not None and per_ >= .50: why.append("gross_per")
        if len(x) / sr > 20.0: why.append("too_long_for_trainer")   # the trainer drops rows > 20 s (max_seconds): keep row counts matched
        rows.append({"filename": r["filename"], "language": L, "role": r["role"], "frames": r["frames"], "per": per_, "ratio": ratio,
                     "loop": lo.get("loop_score"), "stat": lo.get("stationary_share"), "vrx": vrx, "drop": why, "wav": str(rd / f"teach_{L}" / r["file"]), "dur": len(x) / sr})
        for w in why: drop[w] += 1
        if not why: keep[r["filename"]] = rows[-1]
n = len(rows); rate = len(keep) / n if n else 0
(rd / "gate.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
plan = json.load(open(J / "plan.json")); man = [json.loads(l) for l in open(J / "train.jsonl", encoding="utf-8")]
by = {r["filename"]: r for r in man}
own_prompt = {it["filename"]: it["voices"]["host"] for L in ("ta", "kab") for it in json.load(open(rd / f"items_{L}.json"))["items"]}
# pin every original row's prompt to the trainer's B30M assignment, so the added teacher rows never change the prompt pool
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
                            "prompt_audio": own_prompt[r["filename"]], "source": f"teacher {'B11' if r['language'] == 'ta' else 'KC'} seed 11 (weekend B30D)"})
            nr.append({**r, "filename": fn})
        else:
            nr.append(r)
    roles[role] = nr
out.mkdir(parents=True)
plan2 = {**plan, "roles": roles, "audit": {**plan["audit"], "arm": "b30d_distill", "construction_b30d": "B30M plan; kept target / twin rows -> teacher renderings (B11 for ta, KC for kab), dropped rows stay real; replay identical"}}
(out / "plan.json").write_text(json.dumps(plan2, ensure_ascii=False, indent=1) + "\n")
(out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new_man))
(out / "eval.jsonl").write_text("")
nm = {r["filename"]: r for r in new_man}
used = roles["train_target"] + roles["train_twin"] + roles["train_replay"]
(out / "used.jsonl").write_text("".join(json.dumps(nm[r["filename"]], ensure_ascii=False) + "\n" for r in used))
fr = lambda rs: round(sum(float(nm[r["filename"]].get("duration") or 0) for r in rs) * 12.5)
b_fr = round(sum(float(by[r["filename"]].get("duration") or 0) for role in ("train_target", "train_twin") for r in plan["roles"][role]) * 12.5)
ex = {"teacher_rows": len(keep), "rows": n, "keep_rate": round(rate, 4), "drop_reasons": dict(drop), "target_frames_b30m_real": b_fr,
      "target_frames_b30d": fr(roles["train_target"] + roles["train_twin"]), "replay_identical": roles["train_replay"] == plan["roles"]["train_replay"],
      "by_language_kept": dict(collections.Counter(r["language"] for r in keep.values())), "plan_sha256": hashlib.sha256((out / "plan.json").read_bytes()).hexdigest()}
ex["frames_rel_diff"] = round(abs(ex["target_frames_b30d"] - b_fr) / b_fr, 4)
ex["status"] = "PASS" if rate >= .90 and ex["replay_identical"] else "BLOCKED"
(out / "EXPOSURE.json").write_text(json.dumps(ex, ensure_ascii=False, indent=1) + "\n")
print(json.dumps(ex, ensure_ascii=False))
PY
cat $RD/gate.log
ST=$(python3 -c "import json;print(json.load(open('$OUTJ/EXPOSURE.json'))['status'])" 2>/dev/null || echo MISSING)
[ "$ST" = PASS ] || res BLOCKED "teacher integrity gate: plan status $ST (keep rate < 90 % or build failed)"
timeout 1800 bash $WK/stit_arm_compare.sh $OUTJ $SH/joint/stit_phonemes_targeted.json > $RD/stit.log 2>&1
cat $RD/stit.log
grep -q "stit_preflight: rc=0" $OUTJ/stit_preflight.log || res BLOCKED "STIT preflight on the distillation plan not rc 0"
chmod a-w $OUTJ/plan.json $OUTJ/train.jsonl $OUTJ/used.jsonl $OUTJ/EXPOSURE.json
python3 -c "import json;e=json.load(open('$OUTJ/EXPOSURE.json'));c=json.load(open('$OUTJ/STIT_COVERAGE_COMPARE.json'));json.dump({'status':'COMPLETE','slot':'B30D','keep_rate':e['keep_rate'],'drop_reasons':e['drop_reasons'],'frames_rel_diff':e['frames_rel_diff'],'coverage':c['status']},open('$RD/results.json','w'),indent=1)"
cat $RD/results.json; echo JOB_DONE
