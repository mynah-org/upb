# U7G readout forwarded to DGX1 (B00; written 2026-12-04 ~23:05 UTC)

Source: regression/u7_redundancy/out/U7F.{txt,json} (frozen u7_eval.sh full chain; runs U7G-F-eval-inlang-20261204T201453Z PASS,
U7G-F-eval-panel-20261204T210245Z COMPLETE, gen 4362 s, scoring 5870 records H1_SCORE_DONE). Arms = Mixed23 + delta_004000 of
U7G-F-train-{a,b,c,d}. Native/host seed 11, replay seeds 11/12, preregistration PREREG_U7_20261204.md (sha e43b760c).
Branch per spec: complete chunks forwarded; the primary host question is a supported NULL (not a positive), so this is
the "FAIL / negative" branch for host reuse with in-language donor gains intact.

- In-language donor floor (q|k, 150 items): every arm far above base. Kabyle: a +.59 [.47,.72], b +.51 [.35,.66],
  c +.55 [.44,.67], d +.59 [.46,.71] (d vs base); Arabic: a +.49, b +.64 [.53,.74], c +.45, d +.55; FA never rises (upper <= .14).
- PRIMARY (unseen host voices, 165 held-out q|k pairs): every contrast ~ : b-a -.006 [-.055,.036], b-c +.024 [-.012,.061],
  b-base -.006 [-.055,.042], d-base +.030 [-.012,.073]; host d of every system <= .07 (base .036). Reading: data
  composition does not unbind the voice gate -> mechanism change (U8 / voice invariance) is the next lever, not more data mix.
- Secondary b-d (Arabic with vs without q evidence, dose matched): -.036 [-.085,.012] (~).
- Kabyle-voice condition: all arms >> base (a +.41, b +.28, c +.19, d +.38); c < a (-.21 [-.29,-.14]).
- Arabic-voice condition: a, b >> base; c ? .
- Held-out-only sensitivity: host contrasts -.06..+.01 (unchanged conclusion).
- Frozen preserve gate per arm: a PASS, b PASS, c INCONCLUSIVE, d PASS.
- Limits (from the readout): probes validated on Kabyle and native Arabic only; European host cells calibrated for false
  alarm on real host speech only; one training seed, one core draw, no listening.
