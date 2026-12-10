#!/usr/bin/env bash
# CPU validation of revision 4 (v4/: revision 3 + shared history noise in the contrast pass, ledger NA-I03) beside
# the untouched revision 3. (1) with the option OFF a revision-4 run must be bit-identical to a revision-3 run of the
# same command (the change does nothing else); (2) with the option ON (and every other corrected path) stop + resume
# and a straight rerun must be bit-identical to the straight run (run_acq3_cpu_resume.sh of v4).
# usage: validate_v4.sh TAG PARENT -> runs/AUDIT-EVIDENCE/r4_equivalence_<TAG>.json, runs/ACQ3-CPURESUME-R4<TAG>A/cpu_resume.json
set -uo pipefail
TAG=${1:?}; PARENT=${2:?}
R9=/home/user/fable-upb-staging/regression/upb_native_r9
PY=/home/user/mynah-s2s/.venv-v2/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 TOKENIZERS_PARALLELISM=false
OPTS=(--device cpu --scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos --steps 6 --save-every 3,6 --eval-every 3
      --max-donor-rows 40 --max-replay-rows 35 --max-dev-rows 8 --replay-stratified --twin-weight 1.0 --twin-frame-frac 0.25
      --twin-pairs "q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s" --anchor-z-weight 0.5 --anchor-eos-weight 0.2
      --voice-dropout 0.5 --warmup 2 --no-initial-save)
A=ACQ3-R4EQ-$TAG-V3; B=ACQ3-R4EQ-$TAG-V4
nice -n 15 bash "$R9/v3/run_acq3_train.sh" "$A" "$PARENT" "${OPTS[@]}"; RC3=$?
nice -n 15 bash "$R9/v4/run_acq3_train.sh" "$B" "$PARENT" "${OPTS[@]}"; RC4=$?
( cd "$R9/v3" && sha256sum -c SOURCES.sha256 --quiet ) && ( cd "$R9/v4" && sha256sum -c SOURCES.sha256 --quiet ) || { echo "deployed sources differ from their lists" >&2; exit 5; }
"$PY" "$R9/v4/payload_compare.py" "$R9/runs/$A/train" "$R9/runs/$B/train" 3 --ignore-config sources --ignore-config contrast_history > "$R9/runs/AUDIT-EVIDENCE/r4_equivalence_$TAG.compare3.json" 2>> "$R9/runs/AUDIT-EVIDENCE/r4_equivalence_$TAG.compare.err"; CRC3=$?
"$PY" "$R9/v4/payload_compare.py" "$R9/runs/$A/train" "$R9/runs/$B/train" 6 --ignore-config sources --ignore-config contrast_history > "$R9/runs/AUDIT-EVIDENCE/r4_equivalence_$TAG.compare.json" 2> "$R9/runs/AUDIT-EVIDENCE/r4_equivalence_$TAG.compare.err"; CRC=$?
"$PY" - "$R9" "$A" "$B" "$TAG" "$RC3" "$RC4" "$CRC" "$CRC3" <<'PY'
import hashlib, json, os, sys, time
r9, a, b, tag, rc3, rc4, crc, crc3 = sys.argv[1:9]
try:
    cmp = json.load(open(f"{r9}/runs/AUDIT-EVIDENCE/r4_equivalence_{tag}.compare.json"))
except Exception as exc:
    cmp = {"identical": False, "error": f"{type(exc).__name__}: {exc}"}
cfg = lambda n: json.load(open(f"{r9}/runs/{n}/train/config.json"))  # noqa: E731
tel = lambda n: [json.loads(x) for x in open(f"{r9}/runs/{n}/train/train_telemetry.jsonl")]  # noqa: E731
d = lambda v: hashlib.sha256(open(f"{r9}/{v}/SOURCES.sha256", "rb").read()).hexdigest()  # noqa: E731
try:
    s3, s4 = cfg(a)["sources"], cfg(b)["sources"]
    changed = sorted(k for k in set(s3) | set(s4) if s3.get(k) != s4.get(k))
    t3, t4 = tel(a), tel(b)
    same_tel = [{k: v for k, v in x.items() if k not in ("elapsed_s", "twin_history_rms")} for x in t3] == [{k: v for k, v in x.items() if k not in ("elapsed_s", "twin_history_rms")} for x in t4]
    margin_ran = len(t4) == 6 and len(t3) == 6 and all(x.get("twin") is not None for x in t4) and all(x.get("twin_history_rms") == 0.0 for x in t4)
    marker = cfg(b).get("contrast_history") == "noised_with_history_noise" and "contrast_history" not in cfg(a)
except Exception as exc:
    changed, same_tel, margin_ran, s4, marker = [f"{type(exc).__name__}: {exc}"], False, False, None, False
ok = rc3 == rc4 == crc == crc3 == "0" and cmp.get("identical") is True and same_tel and margin_ran and marker and changed == ["upbn/acquire3.py", "upbn/objective3.py"]
res = {"schema": "upb-r4-equivalence/1", "status": "COMPLETE" if ok else "FAILED", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "claim": "with history noise off, revision 4 is bit-identical to revision 3 (final checkpoint payload, results, telemetry, progress)",
       "launch_rc": {"v3": int(rc3), "v4": int(rc4)}, "compare_rc": int(crc), "compare_step3_rc": int(crc3), "revision_marker_in_v4_config_only": marker, "compare": cmp, "telemetry_equal_apart_from_the_new_field": same_tel,
       "margin_ran_with_zero_history_noise": margin_ran, "files_changed_between_revisions": changed,
       "sources_digest": d("v4"), "sources_digest_v3": d("v3"), "sources": s4}
out = f"{r9}/runs/AUDIT-EVIDENCE/r4_equivalence_{tag}.json"
with open(out + ".tmp", "w") as f:
    json.dump(res, f, indent=1); f.flush(); os.fsync(f.fileno())
os.replace(out + ".tmp", out)
print(json.dumps({k: v for k, v in res.items() if k not in ("compare", "sources")}, indent=1))
sys.exit(0 if ok else 4)
PY
EQ=$?
bash "$R9/v4/run_acq3_cpu_resume.sh" "R4$TAG" "$PARENT"; RES=$?
# the option really reached the margin pass in the resume experiment (history noise 0.15 there): measured level on every logged step of the three runs
"$PY" - "$R9" "R4$TAG" <<'PY'
import json, sys
r9, tag = sys.argv[1:3]
bad = []
for x in "ABC":
    tel = [json.loads(l) for l in open(f"{r9}/runs/ACQ3-CPURESUME-{tag}{x}/train/train_telemetry.jsonl")]
    if len(tel) != 6 or not all(0.075 < (t.get("twin_history_rms") or 0) < 0.225 for t in tel):
        bad.append((x, [t.get("twin_history_rms") for t in tel]))
print("margin history noise measured in the resume runs:", "ok" if not bad else bad)
sys.exit(1 if bad else 0)
PY
LVL=$?
echo "equivalence rc=$EQ cpu_resume rc=$RES level rc=$LVL"
[[ $EQ -eq 0 && $RES -eq 0 && $LVL -eq 0 ]]
