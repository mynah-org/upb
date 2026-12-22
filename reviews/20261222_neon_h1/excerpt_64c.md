### 64c. TF v3 paired differential (2026-12-22, PREREGISTERED; supersedes sec.64b bands)

Neon H8 consult (reviews/20261222_neon_h8/): naive TF v2 trim is
non-discriminating by causality (pre-trim states bit-identical to v1;
post-trim free-tail firing confounds stream-end tracking with
discontinuity response). The sec.64b decision bands above are
SUPERSEDED by this paired-differential design; the v2 smoke already
run (pt11v2, counts identical to v1) stands as a descriptive data
point only. TF v1 measured results (sec.64/64b) are unchanged.

Design (tf_eos.py extensions, default off; pure helpers pinned by
tests/test_tf_eos_v3.py):
- `--trim-frac F`, F in {1.0, 0.5} (other values refused): pre-encoded
  GT latents sliced at round(F*Tend_frames); Tend = midpoint of the
  labelled [end_min,end_max] interval (audio clock, FPS=12.5 =
  eos_replay.FPS, asserted at receipt). Judged items only; unjudged
  items run untrimmed and are recorded with trim_len null.
- `--silence-continue S`, S=25 (Neon +25 frames): after the trim,
  S Mimi-encoded digital-silence latent frames (3 s silence encoded
  once per run, normalised identically to GT) are fed instead of a
  free tail. Refused without --trim-frac and combined with the v2
  --trim-content-end flag (mutually exclusive trims). Flag values
  are canonical-spelling only (frac exactly "1.0"/"0.5", silence
  exactly "0"/"25", `--trim-content-end` exactly "0"/"1"; `=` forms
  refused; review F1/F2/F6, reviews/20261222_tfrev3/). A requested
  trim longer than the encoded GT is CLIPPED to the encoded length
  (silence then starts at the physical audio end), recorded per
  item as trim_requested vs trim_len with a receipt count, and
  clipped items leave the paired primary denominator — smoke
  pt11v3f10 evidence: 6/34 judged pt items overshoot by 3-81
  frames, so refuse-the-run (the first F4 fix) would have killed
  the batch; amended before any v3 batch entry ran.
- Index convention (hook-pinned): exact[0] is the boundary step (no
  injection); GT frame i is injected at step i+1, so the last
  GT-influenced logit index is trim_len and silence-relative logit
  k (1-based) is exact[trim_len+k].
- Cells: per judged item, paired {trim 1.0, trim 0.5} x silence-cont
  25, arms PAR23 + D3A3000, panel pt (34) + pv (90). Same parent,
  recipe seed 11 evaluator settings frozen in sec.64 (cfg=2, seed=11,
  lang-mode true, EOS silenced); smoke ONE entry first (D3A3000 pt,
  trim 1.0), read its TF_RECEIPT/output files, then the rest.

Primary endpoint: uncensored firing rate per cell (any exact logit
> -1 strictly within the 12 silence-fed logits after trim_len; a run
ending before the window fills is window_censored, reports
window_fired=null, and is excluded from the paired denominator —
never counted as firing; free-tail steps are never labelled
silence-relative) + paired delta-logit
Dl(k) = logit_Tend(trim+k) - logit_0.5Tend(0.5trim+k), k in {3,6,12}
(silence-relative indices as above), median + paired bootstrap CI
over judged items per panel/arm-pair. Secondary: logit@Tend and
max logit in [Tend-4, Tend] (already measured in v1).

Branch rule (Neon reconciliation, reviews/20261222_neon_h8/):
- A1: fires after Tend-trim AND NOT after 0.5*Tend-trim -> content
  completion is tracked; do NOT run H8-lite; investigate H1
  (trailing-silence/target-end shift PAR23 vs D3a) and free-run vs
  TF calibration.
- A2: fires after BOTH trims -> acoustic silence/discontinuity
  trigger, not text completion -> H8-lite redesigned (sec.64d owed)
  becomes eligible as the next training screen.
