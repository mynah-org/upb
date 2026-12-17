# Neon #4 reconciliation — M2 boundary_gaps (2026-12-17)

Source: `NEON_RAW4_20261217.txt` (25,720 B, marker+4 files). All six blocking
defect groups CONFIRMED in source and FIXED in revision `e2779e1f…`:
1. Float-edge classification — classify on rounded gap; classify_gap_s raises
   on negative/non-finite. Regression: computed 0.3−0.2 → B1 (was B0),
   0.7−0.4 → B2 (was B1).
2. words_target IPA bypass — identity always checked; words_target must be
   non-bool int equal to len(wt).
3. String-`split` crash — isinstance guard in reference_item.
4. Sidecar/source joins fail closed (missing filename, missing path,
   non-dict inline words).
5. Coverage contract — partial alignment computes gaps only on consecutive
   aligned pairs (no bridging), counts unaligned/skipped; _report records
   actual a.min_coverage and gaps_by_class_by_clock.
6. Dropped/collapsed phones abstain (`phones_dropped_or_collapsed`),
   FRAME_S sanity vs lp frames (`frame_clock_mismatch`), verify_error
   recorded, energy proxy fails on non-finite levels + bridges <min_run
   active spikes.

Tests: 33 pass on fixed revision; the 9 new Neon regression tests FAIL on
the prior revision (`fe4fa4cd…`, verified via stash round-trip: 9 failed /
24 passed old vs 33 passed new). Prior worker smoke marked SUPERSEDED for
the reference-row class counts (one 0.10s-edge gap reclassifies B0→B1 under
rounding: now B0×2/B1×2); fixed-revision smokes re-run on dgx from /tmp
(reference join measured; forced generation measured 13/13, B0×10/B1×2
unchanged).

Validity (Neon Q2, adopted as binding limits in RESEARCH_TOOLS §29b):
CTC-Viterbi is a word-boundary anchor, not a raw pause instrument; opposite-
sign biases (data_N spillover vs CTC blank inflation) forbid pooling raw
gaps across sides; coverage==1.0 proves nothing about completion. Quotable
generation-side gaps require the human-labelled fixture + per-language
calibration (recall + twin FA) — not done; M2 stays Experimental.

T3 (Neon Q3): conditionally well-posed AFTER these fixes; binding build
contract recorded in the night-2 receipt addendum. Pre-build inference
pre-check (B3 on 3–6s self_split FR panel) is the cheapest next step and
needs no training — queued as morning work, not run tonight (GPU chains
occupied by §33/§34).

Verdict applied: boundary_gaps SHIP-WITH-FIXES → fixes applied + regression
evidence; status remains Experimental/provisional pending human calibration.
Worker trees hold the prior revision (dgx) / staging only (dgx2) until an
idle-window symmetric deploy — recorded asymmetry, no task depends on it
tonight.
