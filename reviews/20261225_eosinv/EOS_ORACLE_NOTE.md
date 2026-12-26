# EOS-suppression oracle counterfactual (2026-12-25 night)

Design (Neon Q3): same manifest/seed-11 prefix; natural stopping
(FREECAP/pt, D3A3000) vs EOS-silenced continuation (EOSORACLE pt_silenced,
threshold 1e9, cap 375) + FREECAP/pt_silenced captures. Content realized
fraction per item = forced-alignment phone coverage (pinned recognizer,
collapsed ids, fixed phone-index Viterbi; last-phone-index reached / total).
Receipt: `oracle_v1.json` (100 items).

## Result

| group | n | natural coverage median | silenced coverage median | items gaining >5% |
|---|---|---|---|---|
| premature-proxy (ratio<0.8) | 18 | 1.0 (min 1.0) | 1.0 | 0/18 |
| complete controls | 80 | 1.0 | 1.0 | 0/80 |

Every premature-proxy item (ratios 0.44–0.80) already reaches the final
target phone at natural stop. Silenced continuations run to the 375-frame
cap with zero additional ordered phone recovery. EOS logits at t_nat from
silenced traces are in the receipt rows (`eos_logit_at_tnat`,
`eos_logit_max_pre_tnat`).

## Interpretation (Pattern 3 of Neon Q3 taxonomy)

On PT100/D3A3000, duration-ratio "premature" stopping does NOT truncate
content: the denominator (reference duration incl. silence/pauses) makes
faster/tighter generations look premature. Delaying EOS buys babble/silence
tail, not content. The EOS problem on this panel is therefore NOT
stop-timing; remaining EOS pathologies (late/cap, AR panel) need
content-labelled measurement of the same kind before any intervention.

Caveats (do not over-read):
- Coverage = visited-final-phone under constrained CTC path; a 1-frame
  spurious visit is not excluded (per-phone durations in receipt
  `end_frame_by_phone` allow a stricter audit; not done tonight).
- Recognizer alignment on generated PT audio with tilde-stripped IPA
  (alignment-only normalization, recorded in eos_oracle_analyze.py).
- One checkpoint, one panel, one seed. AR/D3b panels may differ (their
  premature proxies were worse: ar median ratio 0.695 in gallery scan).

## Consequence for Track B

1. Duration-ratio proxy bands (SCAN_ANALYSIS) must not be read as content
   loss rates. The permanent EOS battery (PROTOCOL.md) needs a
   content-labelled leg (alignment coverage or STIT legs) as primary;
   duration bands demoted to screening signals.
2. EOS-suppression/threshold-delay interventions have NO headroom on
   PT/D3a by this measure. Controller/threshold work should target panels
   where oracle gains exist first (measure AR/D3b next).
3. Variant-(a) pathology result reinterpretation: terminal p_hat AUC 0.72
   on premature-proxy labels may partly track duration/rate rather than
   missing content (labels now known to be content-complete) — consistent
   with the elapsed-confound caution in INDUCTION_PREREG.

Next: repeat oracle on AR panel (D3b gallery checkpoint, ar subset) where
premature proxies were worst, before selecting any EOS intervention.
Receipt: reviews/20261225_eosinv/oracle_v1.json

## Addendum 2026-12-26: AR panel oracle (ARORACLE-NAT/SIL, PASS)

Same protocol on the Arabic panel (100 items, D3b-line checkpoint;
`oracle_ar_v1.json`). Result replicates PT exactly:

- premature band (duration ratio <0.8): n=30, natural-stop coverage
  median 1.0, silenced coverage median 1.0, fraction gaining >0.05
  coverage from EOS suppression = 0.0.
- complete band: n=70, coverage 1.0 / 1.0, gain 0.0.
- EOS logit at natural stop (silenced traces): premature median +3.83,
  complete +3.38; max pre-stop logit ≈ −5.9 / −5.4 (no early spikes).

Interpretation: on two independent panels (PT/D3a, AR/D3b-line) the
duration-ratio "premature" label does not identify missing content,
and EOS-suppression has no measurable headroom. The gallery-scan AR
median ratio 0.695 reflects faster-than-reference realizations with
content intact, not truncation. Track B consequence: no threshold-delay
or suppression-controller screen is justified on current evidence; any
future EOS intervention must first demonstrate content-labelled defects
(omissions/babble by alignment coverage), not duration proxies.
