# TF v3 independent review — reconciliation (2026-12-22)

Review: OpenCode wrapper, model `opencode/muse-ember-1.1-free#max`,
read-only tools only (glob/read/grep), exported workspace hash
unchanged (`98ebbe1a…`). Verdict: **PASS WITH FINDINGS** —
no blocker on the preregistered path. Prompt/answer in this dir
(`REVIEW_PROMPT.md`, `opencode_review.md`/`.jsonl`).

Classification of findings (all CONFIRMED by code reading unless
noted; fixes landed before any v3 batch entry ran — the smoke
entry queued on the pre-fix code is a mechanics check only and its
cell is re-run under the fixed code with a fresh output dir):

- F1 (`=`-form flags escape validation, leak to evaluator): FIXED.
  parse_tf_v3_flags refuses `--trim-frac=`/`--silence-continue=`/
  `--trim-content-end=` prefixes outright.
- F2 (S=25 not enforced; free-tail steps labelled silence-relative):
  FIXED. Silence must be exactly "0" or "25"; silence_endpoint
  takes silence_len and only reports k <= silence_len; §64c amended.
- F3 (window_fired true on a censored partial window): FIXED.
  Censored => window_fired=null (unknown); paired analysis excludes
  censored items from the denominator and counts them separately.
  Test now pins a partial-window crossing staying null.
- F4 (no trim_len <= GT-length guard): FIXED AMENDED after the
  smoke. First fix refused the run; smoke pt11v3f10 (pre-fix code)
  then showed 6/34 judged pt items with labelled Tend beyond the
  encoded audio (overshoot 3-81 frames), so refuse-the-run would
  kill every batch cell. Final fix: clip the effective trim to the
  encoded GT length in both trim branches, record trim_requested
  vs trim_len per item plus a receipt n_trim_clipped count, and
  exclude clipped items from the paired primary denominator
  (sec.64c amended; analysis script counts them). Silence starts
  at the physical audio end for clipped items, which is exactly
  the stream-end the differential contrasts against 0.5*Tend.
- F5 (all-unjudged run still COMPLETE): FIXED. Receipt gains
  n_trimmed/n_silenced; a frac run trimming nothing, or a silence
  run silencing nothing, is FAILED with no traces written.
- F6 (loose spellings "1"/"01"/"1e0"; --trim-content-end 01 off):
  FIXED. Canonical spellings only for all three flags.
- F7 (no wrapper hash / schema provenance): FIXED (additive).
  Marker and receipt now carry tf_eos_sha256. Schema strings kept
  (additive fields; legacy consumers use .get/defaults).
- F8 (post-run section unprotected; late FPS check): PARTIALLY
  FIXED. Both-bounds guards added for classify/tend (partial
  labels now read unjudged). FPS assert verified fail-closed by
  the reviewer (no traces, FAILED) but remains post-generation as
  preregistered ("asserted at receipt"); eos_replay import failure
  leaving no receipt is accepted residual risk identical to v1
  (marker + evaluator outputs persist for diagnosis).
- F9 (test gaps): FIXED for the pure layer. New pins: `=` forms,
  canonical spellings, S-rejection set, window upper/lower bounds
  (only trim+12 fires / trim+13 fires / trim+0 fires), exact
  boundary lengths, short-silence free-tail labelling. Hook,
  encoding and judged-gating remain worker-smoke-verified, not
  pure-tested (accepted; smoke reads receipt fields per item).

Behaviour when flags absent: reviewer confirms generation effect
unchanged; artefact bytes gain additive fields only (intended).

NOT verified by this review: worker execution of the new code
(smoke under fixed code owed before batch entries are queued);
convert_audio behaviour on all-zero input (reviewer Q3 hypothesis
— the smoke's silence_latents path exercises it; NaN latents would
show as degenerate traces and are checked at smoke read).
