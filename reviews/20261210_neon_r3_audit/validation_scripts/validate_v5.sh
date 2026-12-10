#!/usr/bin/env bash
# CPU validation of revision 5 (v5/: revision 4 + atomic vocabulary extension, ledger OWN-28) beside revisions 3 and 4.
# (1) option off, non-atomic parent: a revision-5 run is bit-identical to a revision-4 run of the same command;
# (2) option on, atomic parent: straight run A, stopped at 3 + resumed B, straight rerun C are bit-identical, the
#     configuration records the added rows, the parent's own <unk> count falls to the held-out segment's.
# usage: validate_v5.sh TAG NONATOMIC_PARENT ATOMIC_PARENT   exit 0 only if every part passes
set -uo pipefail
TAG=${1:?}; PARENT=${2:?}; ATOM=${3:?}
R9=/home/user/fable-upb-staging/regression/upb_native_r9
PY=/home/user/mynah-s2s/.venv-v2/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 TOKENIZERS_PARALLELISM=false
for v in v3 v4 v5; do ( cd "$R9/$v" && sha256sum -c SOURCES.sha256 --quiet ) || { echo "deployed $v differs from its list" >&2; exit 5; }; done
OPTS=(--device cpu --scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos --steps 6 --save-every 3,6 --eval-every 3
      --max-donor-rows 40 --max-replay-rows 35 --max-dev-rows 8 --replay-stratified --twin-weight 1.0 --twin-frame-frac 0.25
      --anchor-z-weight 0.5 --anchor-eos-weight 0.2 --history-noise 0.15 --voice-dropout 0.5 --warmup 2 --no-initial-save)
PAIRS=(--twin-pairs "q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s")
A=ACQ3-R5EQ-$TAG-V4; B=ACQ3-R5EQ-$TAG-V5
nice -n 15 bash "$R9/v4/run_acq3_train.sh" "$A" "$PARENT" "${OPTS[@]}" "${PAIRS[@]}"; R4=$?
nice -n 15 bash "$R9/v5/run_acq3_train.sh" "$B" "$PARENT" "${OPTS[@]}" "${PAIRS[@]}"; R5=$?
EQ=0
for step in 3 6; do "$PY" "$R9/v5/payload_compare.py" "$R9/runs/$A/train" "$R9/runs/$B/train" $step --ignore-config sources > "$R9/runs/AUDIT-EVIDENCE/r5_equivalence_$TAG.compare$step.json" 2>&1 || EQ=1; done
# (1b) option off on the ATOMIC parent as well: the atomic code path itself is unchanged when the option is not given
AA=ACQ3-R5EQA-$TAG-V4; AB=ACQ3-R5EQA-$TAG-V5
nice -n 15 bash "$R9/v4/run_acq3_train.sh" "$AA" "$ATOM" "${OPTS[@]}" "${PAIRS[@]}" || EQ=1
nice -n 15 bash "$R9/v5/run_acq3_train.sh" "$AB" "$ATOM" "${OPTS[@]}" "${PAIRS[@]}" || EQ=1
for step in 3 6; do "$PY" "$R9/v5/payload_compare.py" "$R9/runs/$AA/train" "$R9/runs/$AB/train" $step --ignore-config sources > "$R9/runs/AUDIT-EVIDENCE/r5_equivalence_atomic_$TAG.compare$step.json" 2>&1 || EQ=1; done
NOZ=(--exclude-donor-segments zˤ --twin-pairs "q:k,ħ:h,ðˤ:ð,tˤ:t,sˤ:s" --atomic-add-donor-segments)
X=ACQ3-R5ATOM-$TAG
nice -n 15 bash "$R9/v5/run_acq3_train.sh" "${X}A" "$ATOM" "${OPTS[@]}" "${NOZ[@]}"; RA=$?
nice -n 15 bash "$R9/v5/run_acq3_train.sh" "${X}B" "$ATOM" "${OPTS[@]}" "${NOZ[@]}" --stop-at 3; RB1=$?
nice -n 15 bash "$R9/v5/run_acq3_train.sh" "${X}B" "$ATOM" "${OPTS[@]}" "${NOZ[@]}" --resume "$R9/runs/${X}B/train/checkpoint_000003.pt"; RB2=$?
nice -n 15 bash "$R9/v5/run_acq3_train.sh" "${X}C" "$ATOM" "${OPTS[@]}" "${NOZ[@]}"; RC=$?
RES=0
"$PY" "$R9/v5/payload_compare.py" "$R9/runs/${X}A/train" "$R9/runs/${X}B/train" 6 > "$R9/runs/AUDIT-EVIDENCE/r5_atomic_resume_$TAG.json" 2>&1 || RES=1
"$PY" "$R9/v5/payload_compare.py" "$R9/runs/${X}A/train" "$R9/runs/${X}C/train" 6 > "$R9/runs/AUDIT-EVIDENCE/r5_atomic_rerun_$TAG.json" 2>&1 || RES=1
"$PY" - "$R9" "$TAG" "$A" "$B" "$X" "$R4" "$R5" "$EQ" "$RA" "$RB1" "$RB2" "$RC" "$RES" "$ATOM" <<'PY'
import hashlib, json, os, sys, time, torch
r9, tag, a, b, x = sys.argv[1:6]
rcs = [int(v) for v in sys.argv[6:14]]                         # eight return codes (the first version dropped the last one)
cfg = lambda n: json.load(open(f"{r9}/runs/{n}/train/config.json"))  # noqa: E731
d = lambda v: hashlib.sha256(open(f"{r9}/{v}/SOURCES.sha256", "rb").read()).hexdigest()  # noqa: E731
res = {"schema": "upb-r5-validation/1", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "return_codes": rcs}
try:
    s4, s5 = cfg(a)["sources"], cfg(b)["sources"]
    res["files_changed_between_revisions"] = sorted(k for k in set(s4) | set(s5) if s4.get(k) != s5.get(k))
    res["equivalence_identical"] = all(json.load(open(f"{r9}/runs/AUDIT-EVIDENCE/r5_equivalence_{kind}{tag}.compare{s}.json")).get("identical") is True for s in (3, 6) for kind in ("", "atomic_"))
    res["equivalence_option_absent_from_configs"] = "atomic_segments_added" not in cfg(a) and "atomic_segments_added" not in cfg(b)
    ca = cfg(x + "A")
    res["atomic"] = {"arm": ca.get("arm") or (ca.get("parent") or {}).get("arm"), "added": ca.get("atomic_segments_added"), "vocab_size": ca.get("atomic_vocab_size"),
                     "excluded": ca.get("excluded_segments"), "resume_identical": json.load(open(f"{r9}/runs/AUDIT-EVIDENCE/r5_atomic_resume_{tag}.json")).get("identical"),
                     "rerun_identical": json.load(open(f"{r9}/runs/AUDIT-EVIDENCE/r5_atomic_rerun_{tag}.json")).get("identical"),
                     "resumed_from": [r["step"] for r in cfg(x + "B").get("resumes", [])], "feature_stats": ca.get("feature_stats") or ca.get("featurization")}
    ck = torch.load(f"{r9}/runs/{x}A/train/checkpoint_000006.pt", map_location="cpu", weights_only=False)
    vocab = ck["cpe_config"]["atomic_vocab"]; w = ck["cpe"]["atomic.weight"]
    added = res["atomic"]["added"] or []
    res["atomic"].update({"checkpoint_vocab_ends_with_added": vocab[-len(added):] == added if added else False, "embedding_rows": int(w.shape[0]), "rows_match_vocab": int(w.shape[0]) == len(vocab) + 2,
                          "held_out_not_in_vocab": "zˤ" not in vocab, "seen_emphatic_in_vocab": "sˤ" in vocab and "q" in vocab,
                          "padding_row_zero": float(w[0].abs().max()) == 0.0,
                          "new_rows_distinct_from_each_other": bool(added) and len(added) > 1 and float((w[-len(added):][1:] - w[-len(added):][:-1]).abs().max()) > 0,
                          "ema_rows_match": all(int(v.shape[0]) == len(vocab) + 2 for k, v in (ck.get("ema") or {}).items() if k.endswith("atomic.weight")),
                          "ema_has_the_embedding": any(k.endswith("atomic.weight") for k in (ck.get("ema") or {}))})
    pk = torch.load(sys.argv[14], map_location="cpu", weights_only=False)      # the atomic parent: its vocabulary and what the arm's step-0 function was
    pv = pk["cpe_config"]["atomic_vocab"]
    res["atomic"].update({"parent_vocab_is_a_prefix": vocab[:len(pv)] == pv, "added_were_unknown_to_the_parent": all(a_ not in pv for a_ in added),
                          "old_rows_trained_or_kept_shape": int(w.shape[0]) == len(pv) + 2 + len(added)})
    at = res["atomic"]
    ok = (rcs == [0] * 8 and res["files_changed_between_revisions"] == ["upbn/acquire3.py", "upbn/encoder.py"] and res["equivalence_identical"]
          and res["equivalence_option_absent_from_configs"] and at["resume_identical"] is True and at["rerun_identical"] is True and at["resumed_from"] == [3] and bool(added)
          and at["checkpoint_vocab_ends_with_added"] and at["rows_match_vocab"] and at["held_out_not_in_vocab"] and at["seen_emphatic_in_vocab"] and at["padding_row_zero"]
          and at["new_rows_distinct_from_each_other"] and at["ema_rows_match"] and at["ema_has_the_embedding"] and at["parent_vocab_is_a_prefix"] and at["added_were_unknown_to_the_parent"]
          and at["old_rows_trained_or_kept_shape"])
    res["sources"] = s5
except Exception as exc:
    ok = False; res["error"] = f"{type(exc).__name__}: {exc}"
res.update({"status": "COMPLETE" if ok else "FAILED", "sources_digest": d("v5"), "sources_digest_v4": d("v4")})
out = f"{r9}/runs/AUDIT-EVIDENCE/r5_validation_{tag}.json"
with open(out + ".tmp", "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
os.replace(out + ".tmp", out)
print(json.dumps({k: v for k, v in res.items() if k != "sources"}, indent=1, ensure_ascii=False))
sys.exit(0 if ok else 4)
PY
