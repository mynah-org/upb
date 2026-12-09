# PREREG B30D - sequence-level distillation from the specialists into c1_75 (written 2026-12-05 03:08 UTC per worker
`date -u`, before any teacher rendering; coordinator / owner directive 03:00 UTC)

Question: does training the merged checkpoint on the SPECIALISTS' OWN renderings of the consolidation texts (B11 for Tamil,
KC for Kabyle) restore the specialist contrasts better than training on the real audio (B30M), at equal rows, steps, replay?
- Teachers: B11 (a65b2fed) on the 300 Tamil target / twin texts, KC (1a900715) on the 300 Kabyle texts of the B30M plan
  (weekend/shared/joint/targeted); prompts = the trainer's own assignment for each row (assign_prompts seed 20261201); seed 11;
  stock serving settings, wk_gen.py; recognition (wav2vec2 espeak CTC).
- Integrity gate per teacher clip (fixed now): drop if empty / <= 3 frames / max-frame cap; vowel-run excess >= 4 or
  (loop >= .75 and stationarity >= .30) (repetition_check cues, UNCALIBRATED, used only as a conservative filter); teacher /
  real active-speech ratio outside [.70, 1.30] (truncation / continuation); teacher PER >= .50; clip > 20 s (trainer limit).
  Dropped rows stay as the original real rows (row count matched; realised teacher share reported); keep rate < 90 % ->
  BLOCKED (exposure not matched), no training.
- Plan weekend/shared/joint_b30d: the B30M plan with every kept target / twin row pointing at its teacher wav (same text,
  speaker, prompt; filename dst__<orig>); every original manifest row's prompt pinned to its B30M assignment so the added
  teacher rows cannot change the prompt pool; replay identical. STIT preflight rc 0 and STIT coverage vs B30M required.
- Training / evaluation / decision: identical to B30M (scratch base Mixed23 + c1_75, 600 steps, seed 20261201, export vs
  Mixed23, dev seed 11 + stress, bitwise tie, frozen readout vs the specialists, B30 selection rule). Primary paired
  comparisons: B30D - c1_75, B30D - B30M (real-audio consolidation at equal data / steps), and B30D - B30U, on ta ɻ|r, ɭ|l,
  kab ðˤ|ð, q|k, with clip tails. No new trainer or loader code (scripts / config only); if that is not possible -> BLOCKED.
