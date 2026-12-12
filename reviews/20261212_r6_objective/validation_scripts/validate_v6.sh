#!/usr/bin/env bash
# CPU validation of revision 6 (v6/: revision 5 + the detached hinge, the local twin anchor, retention by edited text;
# ledger D12-16) beside revision 5, on this worker.
# (1) options off: a revision-6 run is bit-identical to a revision-5 run of the same command (checkpoints of steps 3
#     and 6; only the source hashes and the five declared new configuration keys, at their off values, may differ);
# (2) options on, end to end through the real trainer and model: 6 steps with every revision-6 term; each logged step
#     holds the terms as finite numbers, both anchors are exactly zero at step 1 (student = stage start), the
#     retention rows are recorded, the telemetry is strict JSON;
# (3) a checkpoint trained with revision-6 terms cannot be resumed (with or without the flags).
# usage: validate_v6.sh TAG PARENT        exit 0 only if every part passes
set -uo pipefail
TAG=${1:?}; PARENT=${2:?}
R9=$HOME/fable-upb-staging/regression/upb_native_r9; PY=$HOME/mynah-s2s/.venv-v2/bin/python; E=$R9/runs/AUDIT-EVIDENCE
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 TOKENIZERS_PARALLELISM=false
for v in v5 v6; do ( cd "$R9/$v" && sha256sum -c SOURCES.sha256 --quiet ) || { echo "deployed $v differs from its list" >&2; exit 5; }; done
OPTS=(--device cpu --scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos --steps 6 --save-every 3,6 --eval-every 3
      --max-donor-rows 40 --max-replay-rows 35 --max-dev-rows 8 --replay-stratified --twin-weight 1.0 --twin-frame-frac 0.25
      --anchor-z-weight 0.5 --anchor-eos-weight 0.2 --history-noise 0.15 --voice-dropout 0.5 --warmup 2 --no-initial-save)
PAIRS=(--twin-pairs "q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s")
A=ACQ3-R6EQ-$TAG-V5; B=ACQ3-R6EQ-$TAG-V6; C=ACQ3-R6ON-$TAG
nice -n 15 bash "$R9/v5/run_acq3_train.sh" "$A" "$PARENT" "${OPTS[@]}" "${PAIRS[@]}" > "$E/r6_$TAG.v5.log" 2>&1; R5=$?
nice -n 15 bash "$R9/v6/run_acq3_train.sh" "$B" "$PARENT" "${OPTS[@]}" "${PAIRS[@]}" > "$E/r6_$TAG.v6.log" 2>&1; R6=$?
EQ=0
for step in 3 6; do "$PY" "$R9/v6/payload_compare.py" "$R9/runs/$A/train" "$R9/runs/$B/train" $step --ignore-config sources --ignore-config twin_detach --ignore-config twin_keep_weight \
  --ignore-config retain_pairs --ignore-config retain_weight --ignore-config retain_frame_frac > "$E/r6_equivalence_$TAG.compare$step.json" 2>&1 || EQ=1; done
ON=(--twin-detach --twin-keep-weight 1 --retain-pairs "z:zˤ,s:sˤ" --retain-weight 1 --exclude-donor-segments "ðˤ,tˤ,rˤ,zˤ,sˤ" --twin-pairs "q:k,ħ:h")
nice -n 15 bash "$R9/v6/run_acq3_train.sh" "$C" "$PARENT" "${OPTS[@]}" "${ON[@]}" > "$E/r6_$TAG.on.log" 2>&1; RON=$?
# (3) both resume directions must be refused; each attempt gets its own run name so nothing is appended to $C
"$PY" "$R9/v6/upbn/acquire3.py" --parent "$PARENT" --model-dir "$HOME/fable-upb-staging/regression/upb_native/english24l" --pocket-root "$HOME/upb-remote-evacuation-20261129/upb-pocket-tts" \
  --donor-manifest "$HOME/fable-upb-staging/run/kab1b/kab_train.jsonl" --donor-dev-manifest "$HOME/fable-upb-staging/run/kab1b/kab_eval.jsonl" --donor-language kab \
  --replay-manifest "$HOME/fable-upb-staging/data/r9pool7s/train.jsonl" --replay-dev-manifest "$HOME/fable-upb-staging/data/mls23clean/dev.jsonl" \
  --out "$R9/runs/$C/train" "${OPTS[@]}" --exclude-donor-segments "ðˤ,tˤ,rˤ,zˤ,sˤ" --twin-pairs "q:k,ħ:h" --steps 8 --resume "$R9/runs/$C/train/checkpoint_000006.pt" > "$E/r6_$TAG.resume_plain.log" 2>&1; RR1=$?
"$PY" "$R9/v6/upbn/acquire3.py" --parent "$PARENT" --model-dir "$HOME/fable-upb-staging/regression/upb_native/english24l" --pocket-root "$HOME/upb-remote-evacuation-20261129/upb-pocket-tts" \
  --donor-manifest "$HOME/fable-upb-staging/run/kab1b/kab_train.jsonl" --donor-dev-manifest "$HOME/fable-upb-staging/run/kab1b/kab_eval.jsonl" --donor-language kab \
  --replay-manifest "$HOME/fable-upb-staging/data/r9pool7s/train.jsonl" --replay-dev-manifest "$HOME/fable-upb-staging/data/mls23clean/dev.jsonl" \
  --out "$R9/runs/$C/train" "${OPTS[@]}" "${ON[@]}" --steps 8 --resume "$R9/runs/$C/train/checkpoint_000006.pt" > "$E/r6_$TAG.resume_terms.log" 2>&1; RR2=$?
"$PY" - "$R9" "$TAG" "$A" "$B" "$C" "$R5" "$R6" "$EQ" "$RON" "$RR1" "$RR2" <<'PY'
import hashlib, json, math, os, sys, time
r9, tag, a, b, c = sys.argv[1:6]
r5, r6, eq, ron, rr1, rr2 = (int(v) for v in sys.argv[6:12])
E = f"{r9}/runs/AUDIT-EVIDENCE"
cfg = lambda n: json.load(open(f"{r9}/runs/{n}/train/config.json"))  # noqa: E731
d = lambda v: hashlib.sha256(open(f"{r9}/{v}/SOURCES.sha256", "rb").read()).hexdigest()  # noqa: E731
problems, res = [], {"schema": "upb-r6-validation/1", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tag": tag,
                     "return_codes": {"v5": r5, "v6_off": r6, "compare": eq, "v6_on": ron, "resume_without_flags": rr1, "resume_with_flags": rr2}}
DECL = {"twin_detach": False, "twin_keep_weight": 0.0, "retain_pairs": "", "retain_weight": 0.0, "retain_frame_frac": 0.25}
try:
    if (r5, r6, eq, ron) != (0, 0, 0, 0):
        problems.append("a run or a comparison did not finish")
    ca, cb = cfg(a), cfg(b)
    for k, v in DECL.items():
        if k in ca or cb.get(k) != v:
            problems.append(f"declared key {k}: must be absent in revision 5 and {v!r} in revision 6 (got {ca.get(k)!r}, {cb.get(k)!r})")
    sa, sb = ca["sources"], cb["sources"]
    res["files_changed_between_revisions"] = sorted(x for x in set(sa) | set(sb) if sa.get(x) != sb.get(x))
    if res["files_changed_between_revisions"] != ["upbn/acquire3.py", "upbn/objective3.py"]:
        problems.append(f"files changed: {res['files_changed_between_revisions']}")
    res["equivalence"] = {}
    for step in (3, 6):
        x = json.load(open(f"{E}/r6_equivalence_{tag}.compare{step}.json")); res["equivalence"][str(step)] = x.get("identical")
        if x.get("identical") is not True or (x.get("checkpoint") or {}).get("config_differences") or (x.get("checkpoint") or {}).get("payload_keys_not_compared"):
            problems.append(f"options off, step {step}: not identical")
    cc = cfg(c)
    lines = [json.loads(x, parse_constant=lambda t: (_ for _ in ()).throw(ValueError("non-standard number " + t))) for x in open(f"{r9}/runs/{c}/train/train_telemetry.jsonl") if x.strip()]
    need = ("twin_keep", "twin_err_true", "twin_err_twin", "retain", "retain_frames", "retain_teacher_separation", "twin", "twin_gap")
    for ln in lines:
        miss = [k for k in need if not isinstance(ln.get(k), (int, float)) or not math.isfinite(ln[k])]
        if miss:
            problems.append(f"options on, step {ln.get('step')}: {miss} missing or not finite")
    first = next((ln for ln in lines if ln.get("step") == 1), None)
    res["on"] = {"steps_logged": [ln.get("step") for ln in lines], "retain_rows": cc.get("retain_rows"), "retain_pairs": cc.get("retain_pairs_parsed"),
                 "step1": {k: (first or {}).get(k) for k in ("twin_keep", "retain", "retain_frames", "retain_teacher_separation", "twin_active")},
                 "last": {k: lines[-1].get(k) for k in ("step", "twin_keep", "retain", "twin_gap", "twin_active", "loss")} if lines else None}
    if not first or first.get("twin_keep") != 0.0 or first.get("retain") != 0.0:
        problems.append("options on: an anchor is not exactly zero at step 1")
    if not cc.get("retain_rows") or not (lines and lines[-1].get("step") == 6):
        problems.append("options on: retention rows not recorded or the run did not reach step 6")
    if not (lines and (lines[-1].get("twin_keep") or 0) > 0 and (lines[-1].get("retain") or 0) > 0):
        problems.append("options on: an anchor is still zero after training steps (not connected?)")
    msgs = {n: open(f"{E}/r6_{tag}.resume_{n}.log", errors="ignore").read()[-400:] for n in ("plain", "terms")}
    res["resume_refusals"] = {n: m.strip().splitlines()[-1] if m.strip() else "" for n, m in msgs.items()}
    if rr1 == 0 or "cannot be continued" not in msgs["plain"]:
        problems.append("a revision-6 checkpoint was resumed without the flags")
    if rr2 == 0 or "resume contract" not in msgs["terms"]:
        problems.append("a resume with revision-6 terms was accepted")
    res["sources"] = sb
except Exception as exc:
    problems.append(f"{type(exc).__name__}: {exc}")
res.update({"status": "COMPLETE" if not problems else "FAILED", "problems": problems, "declared_new_configuration_keys": DECL, "sources_digest": d("v6"), "sources_digest_v5": d("v5")})
out = f"{E}/r6_validation_{tag}.json"
with open(out + ".tmp", "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
os.replace(out + ".tmp", out)
print(json.dumps({k: v for k, v in res.items() if k != "sources"}, indent=1, ensure_ascii=False))
sys.exit(0 if not problems else 4)
PY
