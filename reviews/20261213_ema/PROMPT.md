You are an independent adversarial reviewer. READ ONLY: do not modify anything, do not run jobs.

Scope (small, focused): a change that lets an existing queue runner generate audio from the EMA weights of existing
checkpoints, plus the pre-registration of a raw-versus-EMA diagnostic and the two queue specifications.

Files under review:
- experiments/nc1/run.sh (the diff is below / in CHANGE_UNDER_REVIEW.diff)
- tests/test_nc1_run_weights.py (new)
- docs/SUPERVISED_TRACK.md section 14.1 (new; section 14 gives the context)
- reviews/20261213_ema/specs/spec_w1_ema.json, spec_w2_ema.json, README.md
Context files: standalone/run_generate.sh (the pinned evaluator launcher; it appends "$@" after its own default
options), experiments/nc1/entries.py (builds queue entries from a spec), experiments/nc1/collect.sh and fetch.sh
(worker 1 fetches gen_zx / gen_sx / gen_hx / gen_qx of named arms from worker 2 and scores them),
upbn/train.py (class EMA, ema_decay_at), upbn/acquire3.py (--parent-weights, EMA at a fork).
The pinned evaluator (scripts/eval_upb_native.py at commit 0e369e6) has `--weights {raw,ema}`, default raw; with ema
it overlays ck["ema"] tensors on the model and fails if a tensor has no counterpart.

Answer these, with file:line evidence, most severe first:
1. Correctness of the run.sh change: can raw and EMA output ever share a directory, can the option be silently
   dropped or applied to the wrong step, quoting / `set -u` / empty-array hazards (bash 5.2 on the workers),
   interaction with the retry path (`mv "$D" "$D.failed_..."`), with `score`, `retain`, `cleanup`, collect.sh / fetch.sh.
2. Does `--weights ema` appended AFTER the launcher's defaults really take effect (argparse last-wins), and is there
   any option of run_generate.sh or of the preserve / gen-lang steps it could conflict with?
3. Is the EMA of the checkpoint what section 14.1 says it is (decay schedule, restart at fork, which tensors are
   covered — encoder included or not)? Does the EMA overlay cover the phonetic encoder (cpe) weights or only the
   model? If the encoder is NOT in the EMA, say what "EMA readout" then actually measures.
4. The pre-registration: are the predictions falsifiable, are the reading rules sound, is the two-seed spread a
   defensible yardstick, what confound would make "EMA = raw" or "EMA ≠ raw" misleading (seed, sampling noise of
   one generation seed, panel size), what comparison is missing, what should NOT be concluded.
5. The specifications: wrong panel / checkpoint / revision pairing, an arm whose raw partner does not exist, budget.
6. Tests: what failure would the new tests not catch?
Classify each finding BLOCKER (must fix before queueing) / SHOULD FIX / NOTE. End with a verdict: GO / GO WITH
FIXES (list) / NO-GO. Be concrete and brief; no praise.
