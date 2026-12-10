# Revision-5 verdict recomputed from the finished runs of validate_v5.sh HYB2. The first verdict FAILED on its own
# criterion: the stored configuration lists every option, so revision 5 has one more key (the new option, False) than
# revision 4; payload_compare reports that as a configuration difference and "not bit-identical". Here the declared
# key is named (it must be absent from the revision-4 run and False in the revision-5 run); nothing else is ignored.
set -uo pipefail
R9=/home/user/fable-upb-staging/regression/upb_native_r9; PY=/home/user/mynah-s2s/.venv-v2/bin/python; TAG=HYB2; E=$R9/runs/AUDIT-EVIDENCE
export CUDA_VISIBLE_DEVICES=""
for v in v3 v4 v5; do ( cd "$R9/$v" && sha256sum -c SOURCES.sha256 --quiet ) || exit 5; done
cp -p $E/r5_validation_$TAG.json $E/r5_validation_$TAG.attempt1_FAILED_verdict_criterion.json
RC=0
for pair in "ACQ3-R5EQ-$TAG-V4:ACQ3-R5EQ-$TAG-V5:feature" "ACQ3-R5EQA-$TAG-V4:ACQ3-R5EQA-$TAG-V5:atomic"; do IFS=: read -r a b k <<< "$pair"
  for step in 3 6; do nice -n 15 "$PY" "$R9/v5/payload_compare.py" "$R9/runs/$a/train" "$R9/runs/$b/train" $step --ignore-config sources --ignore-config atomic_add_donor_segments > "$E/r5_equivalence2_${k}_$TAG.compare$step.json" 2>&1 || RC=1; done; done
"$PY" - "$R9" "$TAG" "$RC" <<'PY'
import hashlib, json, os, sys, time
r9, tag, rc = sys.argv[1:4]
E = f"{r9}/runs/AUDIT-EVIDENCE"
old = json.load(open(f"{E}/r5_validation_{tag}.attempt1_FAILED_verdict_criterion.json"))
cfg = lambda n: json.load(open(f"{r9}/runs/{n}/train/config.json"))  # noqa: E731
problems = []
cmps = {}
for k, a, b in (("feature", f"ACQ3-R5EQ-{tag}-V4", f"ACQ3-R5EQ-{tag}-V5"), ("atomic", f"ACQ3-R5EQA-{tag}-V4", f"ACQ3-R5EQA-{tag}-V5")):
    ca, cb = cfg(a), cfg(b)
    if "atomic_add_donor_segments" in ca or cb.get("atomic_add_donor_segments") is not False:
        problems.append(f"{k}: the declared key is not (absent in revision 4, False in revision 5)")
    if "atomic_segments_added" in ca or "atomic_segments_added" in cb:
        problems.append(f"{k}: a vocabulary extension is recorded in an option-off run")
    sa, sb = ca["sources"], cb["sources"]
    ch = sorted(x for x in set(sa) | set(sb) if sa.get(x) != sb.get(x))
    if ch != ["upbn/acquire3.py", "upbn/encoder.py"]:
        problems.append(f"{k}: files changed {ch}")
    for step in (3, 6):
        c = json.load(open(f"{E}/r5_equivalence2_{k}_{tag}.compare{step}.json")); cmps[f"{k}{step}"] = c.get("identical")
        if c.get("identical") is not True or (c.get("checkpoint") or {}).get("config_differences") or (c.get("checkpoint") or {}).get("payload_keys_not_compared"):
            problems.append(f"{k} step {step}: not identical")
at = old.get("atomic") or {}
need = ("resume_identical", "rerun_identical", "checkpoint_vocab_ends_with_added", "rows_match_vocab", "held_out_not_in_vocab", "seen_emphatic_in_vocab", "padding_row_zero",
        "new_rows_distinct_from_each_other", "ema_rows_match", "ema_has_the_embedding", "parent_vocab_is_a_prefix", "added_were_unknown_to_the_parent", "old_rows_trained_or_kept_shape")
problems += [f"atomic: {n} is {at.get(n)!r}" for n in need if at.get(n) is not True]
if at.get("resumed_from") != [3] or not at.get("added"):
    problems.append("atomic: resume step or added rows")
rcs = old.get("return_codes") or []
if rcs[:2] != [0, 0] or rcs[3:] != [0, 0, 0, 0, 0] or rc != "0":
    problems.append(f"return codes {rcs} / recompute {rc}")
d = lambda v: hashlib.sha256(open(f"{r9}/{v}/SOURCES.sha256", "rb").read()).hexdigest()  # noqa: E731
res = {"schema": "upb-r5-validation/2", "status": "COMPLETE" if not problems else "FAILED", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "problems": problems,
       "declared_new_configuration_key": {"atomic_add_donor_segments": False}, "equivalence_identical_ignoring_only_sources_and_the_declared_key": cmps,
       "first_verdict": {"status": old.get("status"), "return_codes": rcs, "kept_as": f"r5_validation_{tag}.attempt1_FAILED_verdict_criterion.json"},
       "atomic": at, "sources_digest": d("v5"), "sources_digest_v4": d("v4"), "sources": cfg(f"ACQ3-R5ATOM-{tag}A")["sources"]}
out = f"{E}/r5_validation_{tag}.json"
with open(out + ".tmp", "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
os.replace(out + ".tmp", out)
print(json.dumps({k: v for k, v in res.items() if k not in ("sources", "atomic")}, indent=1, ensure_ascii=False))
sys.exit(0 if not problems else 4)
PY
