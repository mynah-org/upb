# PREREG B30D Amendment 1 - teacher integrity gate, gross-content rule (written 2026-12-05 03:31 UTC per worker `date -u`,
after the original gate result and BEFORE any B30D training; no model output of B30D training exists)

Original result (kept, unchanged): WKD2-B30D-render -> BLOCKED. Keep rate .462 (277 / 600) < .90; drops: gross_per 310
(ta 106, kab 204), duration_ratio 43, repetition 2, too_long 1. Plan joint_b30d (BLOCKED) stays on disk unchanged.

Discrepancy: the gross rule "teacher PER >= .50" is an ABSOLUTE recogniser threshold. The wav2vec2 espeak recogniser is not
calibrated for Tamil (real-speech PER floor .47, ER-F per.json) or Kabyle (no valid cell): the teachers' median PER is .466
(ta) and .547 (kab), i.e. the rule removed about half of the clips because of the recogniser's floor on these languages,
not because of teacher defects. It measured the instrument, not the teacher.

Revised rule (only this criterion changes): drop when teacher PER - REAL-AUDIO PER (same item, same recogniser, same
reference IPA) >= .20 - the per-clip triage's per-rise threshold - i.e. a clip is gross only relative to what the
recogniser achieves on the real recording of the same sentence. Every other criterion is unchanged (empty / <= 3 frames /
cap; repetition cues; active-speech ratio vs real outside [.70, 1.30]; clip > 20 s). Keep-rate bar .90 unchanged; below it
B30D stays BLOCKED. Why valid: a within-item difference cancels the language-level recogniser floor; it is the comparison
the spec's per-clip bar uses ("calibrated absolute PER rises" are unavailable for ta / kab, relative ones are not).
Output: weekend/shared/joint_b30d_a1 (new directory; the original joint_b30d is never modified). Training / evaluation /
decision identical to PREREG_B30D (name b30d).
