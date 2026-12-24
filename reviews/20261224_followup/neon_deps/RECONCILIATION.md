# Reconciliation — Neon dependency-graph review (2026-12-24)

Source: `ANSWER_RAW.txt` (Neon High, gemini-4-neon-high, --effort high,
--mode plan; marker confirmed, 8 files read). Verdict:
RESTRUCTURE-DEPENDENCIES / PROCEED-WITH-CHANGES. Prompt: `PROMPT.md`.

## Confirmed / adopted

- Owner decoupling directive accepted with merges/splits: merge (B)+(D)
  into one mechanistic progress/patching track; split (B0) words[] audit
  and (A0) scorer/language admissibility screen out as 0-GPU-h
  prerequisites; decouple (C) Track C completely.
- Real blockers kept: per-language calibrated measurer -> automated
  Part A/D3 on that language; probe identifiability -> native
  supervision training; words[] error bounds -> supervision use;
  calibrated PT nasal instrument (or blind listening) -> Track C claim.
- PT v1-v3 + D2B LOCK_FAILED records stay sealed; gates unchanged. Any
  non-PT battery is a new v4 pre-registration: per-language (never
  pooled), per-tier gates, Mimi-roundtrip bridge, fade+pad splices with
  excised-duration logging, DROP_LAST1 stratified by excised duration
  (>=160 ms salient tier; sub-frame tier reported as resolution floor),
  APPEND_BABBLE/REPEAT_TAIL leg, LAST2_SELF control.
- D3 oracle only on a LOCKED language: matched-seed EOS suppression
  +5/+10/+20/+40 frames, R_oracle >= 0.50 Type-1 branch / < 0.30
  Type-2/3 branch, blind spot-listen of recovered tails.
- Track C ranking adopted: blind listening pack (0 GPU-h) first, DSP
  peak-window with the 7-point calibration (per-vowel speaker-disjoint
  AUC, Mimi-RT invariance, muffling negative controls) second, frozen
  SSL probe third; NO new pt-PT recognizer training for Track C.
- D4 ladder adopted: Step 0 mine existing dump (done, see below);
  Step 1 layer-band value-zeroing (not softmax masking); Step 2
  cross-condition activation patching; Step 3 probe-guided low-rank
  steering vs norm-matched orthogonal control.
- "Do not do" list adopted (no gate weakening, no pt_br FT retries, no
  CV procurement to unblock Track C/EOS, no raw words[] as gate, no
  more tens-of-GB dumps).

## Confirmed with evidence modification

- Prefix drift: Neon framed it as a possible ranking/recall ceiling for
  any new battery. Measured on existing D2 v3 output (AUC COMPLETE vs
  DROP_LAST1 by length tertile: short 0.677 / mid 0.711 / long 0.697;
  margin scores ~= p_complete everywhere): ranking does NOT degrade
  with length; the drift is in absolute p_complete calibration
  (global-tau failure on long items, the 28/185 REAL<tau<=LAST2
  cases). v4 consequence: length-stratified pre-registered tau, not a
  scorer-redesign prerequisite. Diagnostic:
  `../prefix_drift_diag.py` (A0 iii executed).
- Deploy skew (Neon P0.1): already resolved before the answer was
  read — worker guard/tests synced to main, capture tests 24/24,
  both budget guards COMPLETE after the dgx2 legacy-entry recovery.

## Rejected / adapted with evidence

- "Italian cleanest lock candidate" (Neon phonological prior): census
  under strict v3 rules gives IT measured = 30.1% only, dominated by
  geminate unlength collapses (s:/n:/f: -> singleton). IT needs a
  declared geminate equiv rule in the v4 contract (design decision)
  before admissibility. By census + final-phone profile, ES is
  cleanest (99.2% measured, 0% reduced finals); EN has the strongest
  instruments but 84.6% strict coverage (dz-split collapses). Final
  language choice awaits A0 prevalence (running) + ES PER-floor
  re-measure (subagent audit: ES floor provisional, n=16).

## Executed tonight (P0)

- D4 Step 0 scan384: broadly distributed signal (top16 = 16.5% of
  score; 259/384 heads > 0.05) — predicts the single-head null;
  layer-band route justified. `../d4_scan384.py`, output in P0 receipt.
- A0 census (lv60 mapping, strict v3 rules) per language: ES 99.2%,
  DE 97.9% (15.9% reduced finals), CS 96.7%, EN 84.6%, IT 30.1%,
  PT 94.4% reproduced. `../lang_census.py`.
- A0 prevalence eval queued/running (EOSDUMP dumps are forced-cap
  traces, invalid for prevalence by design).
- Track C blind listening pack built (15 pairs, 30 comparisons,
  0 missing) and delivered to the owner Mac; rating pending owner.
- words[] B0: historical train_ipa manifests and Omni weights not
  located on dgx1 in bounded search; regeneration blocked on artifact
  location (recorded, not blocking B probe design).

A Neon verdict is scientific input, not an implementation test, gate,
or owner authorization.
