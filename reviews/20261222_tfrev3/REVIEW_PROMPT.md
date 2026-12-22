Independent READ-ONLY implementation review of the TF v3 changes to
`experiments/r9/next/tf_eos.py` (commit 77e80437) in this exported
workspace. Files present: experiments/r9/next/tf_eos.py (full file),
experiments/r9/next/eos_replay.py (FPS/classify reference),
tests/test_tf_eos_v3.py, and the sec.64c preregistration excerpt in
docs/SUPERVISED_TRACK.md (search "64c").

Context: tf_eos.py is a teacher-forced EOS counterfactual wrapper
around a pinned evaluator (sec.64). TF v3 adds two own flags:
--trim-frac {1.0,0.5} (slice pre-encoded GT latents at
round(frac*Tend_frames), Tend = midpoint of labelled
[end_min,end_max], FPS=12.5) and --silence-continue S (append S
Mimi-encoded digital-silence latent frames after the trim instead
of a free tail). Primary endpoint: uncensored firing (any exact
logit > -1) in the 12 logits after trim_len, plus silence-relative
logits at k in {3,6,12}. Flags default off.

Review questions (answer each with file:line evidence):
1. When both new flags are absent, is v1/v2 behaviour byte-for-byte
   unchanged in effect (arming, gt_len semantics, receipt fields,
   evaluator argv stripping)? Trace every changed path.
2. Is flag validation fail-closed? Enumerate flag combinations that
   could silently run a wrong cell (duplicates, missing values,
   silence without frac, both trims, frac spellings like "1"/"01",
   zero/negative/non-integer silence).
3. Silence encoding: is normalization identical to GT encoding
   (same _normalize path, device, dtype, convert_audio handling)?
   Any shape assumption that breaks on the worker?
4. Index convention: hook feeds gt[k-1] at step k (k=0 unmodified);
   silence_endpoint reads exact[trim_len+k]. Is that consistent,
   including the window slice and k=12 boundary? What does
   window_fired/window_censored do on short/exact-length runs?
5. Can silence frames be fed while trim_len is null (endpoint null
   but hook fed silence), or trim applied without the receipt
   recording it? Check judged vs unjudged item handling.
6. FPS assert placement: if eos_replay.FPS != 12.5, does the run
   fail closed with no traces written and status FAILED?
7. Do the tests in tests/test_tf_eos_v3.py actually pin the failure
   modes above, or are any tests vacuous/restating the code?
8. Any other defect: mutation of shared state, exception paths,
   marker/receipt completeness vs the sec.64c preregistration.

Verdict format: overall PASS / PASS WITH FINDINGS / FAIL, then
findings numbered with severity (blocker/major/minor), each with
file:line and the concrete failure scenario. Distinguish measured
code facts from hypotheses. Do not edit anything.
