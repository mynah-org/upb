You are an independent code reviewer. READ ONLY; the workspace is an export of the repository at the commit under
review. Small tools added today and already in use; review each for CORRECTNESS, most severe first, file:line,
with a concrete failing input where you claim a defect:
1. experiments/nc1/stit_manifest.py (+ tests/test_nc1_stit_manifest.py): the manifest it writes for STIT's
   `observe-audio` / `regress` (matched key item + seed; `hit_cap`, `frames`; audio path WAV or FLAC). Anything
   that would make STIT pair the wrong files, count a missing file as present, or read a different audio than the
   one generated.
2. experiments/r9/next/derive_weights_mix.py (+ tests/test_derive_weights_mix.py): a diagnostic checkpoint = raw
   weights with EMA values for the tensors whose EMA name starts with a prefix. Prefix semantics (`model.` vs
   `model.flow_lm.out_eos`: can a prefix select more than intended, e.g. `cpe.mod` also matching `cpe.modifier`
   and `cpe.mod_gate`), dtype handling, whether the pinned evaluator would then evaluate the intended weights
   when called WITHOUT `--weights ema` (standalone/run_generate.sh, scripts/eval_upb_native.py at HEAD is a later
   revision of the pinned one: check how raw weights are loaded), the `--report` arithmetic.
3. experiments/nc1/queue_final.py (+ tests) and the two chains that use it, experiments/nc1/readout_ema.sh and
   experiments/nc1/readout_arms.sh: every wait is bounded and cannot end on an empty or foreign listing; no path
   writes DONE on a partial result; quoting and `set -uo pipefail` hazards; the ssh calls; what happens when the
   peer is unreachable for the whole limit; whether `collect.sh` / `preserve_score.sh` exit statuses mean what the
   chains assume (read those two and experiments/nc1/fetch.sh, analyze.sh).
4. experiments/nc1/run.sh: the EMA guard and the `recorded` check as they are now.
Classify BLOCKER / SHOULD FIX / NOTE; verdict per file. Brief; no praise.
