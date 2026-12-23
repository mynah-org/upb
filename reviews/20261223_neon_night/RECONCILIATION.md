# Neon night consultation — reconciliation (coordinator, 2026-12-23)

Source: `ANSWER_raw.txt` (agy gemini-4-neon-high, marker confirmed, 0 files
inlined — numbers accepted as reported measured facts; code not verified
by Neon). Classification per material finding:

## Q1 lock validity — ACCEPTED with scope restriction

- Confirmed: layer 6 / mean lock is procedurally compliant with §69c as
  written; scientifically it is **scoped to overall+schwa only** and must
  not be exported to §70 or read as calibrated for other vowel pairs.
  §70 stays blocked on cross-vowel evidence regardless of decide69c.
- Accepted actions (CPU, this window): (1) disaggregated per-pair AUCs
  with CIs for all 7 pairs + pooled non-schwa within-pair AUC;
  (2) leave-one-vowel-pair-out layer transfer sweep (fit schwa -> test
  non-schwa and vice versa) across layers 6..20; (3) context
  stratification (oral-only vs nasal-adjacent) if segment metadata
  allows; (4) ũ token-id emission check on real /ũ/ audio (which of
  191/374 lv60 actually peaks at) before any u-pair claim.
- Note: selection bias toward lowest layer under sparse gating is a
  real concern; if LOVPO favours a higher layer for transfer, layer 6
  remains the §69c locked readout and a separate LOVPO-gated lock is
  preregistered for §70 — no retroactive rewrite of §69c.

## Q2 D2 battery — ACCEPTED (design extended before any authoritative lock)

- Defended: LAST1/LAST2 as p_complete defects is mathematically
  unsatisfiable (k<=L' space). Confirmed by Neon independently.
- Accepted extension (coordinator implementing in d2_calib_battery.py):
  add DROP_LAST1/DROP_LAST2 defects — audio trimmed at the forced-align
  boundary before the last 1/2 phones, silence-padded + short fade so
  the verifier cannot shortcut on abrupt cuts; full reference kept.
  TRUNC_ONLY_30 gets the same pad/fade treatment. LAST1/LAST2 remain
  reported controls (over-generation side); an explicit extra-tail
  statistic is deferred unless Part A shows over-generation failures
  that need it (recorded as future option, not silently dropped).

## Q3 D3 oracle — ACCEPTED (one-sided screening interpretation)

- Low R_oracle (after CPU/CUDA parity control) argues against a pure
  Tier-0 guard; high R_oracle does NOT prove Tier-0 sufficiency
  (conditioning-on-failure + open-loop blind spots). D3 script header
  and receipt must carry this asymmetry; decision boundary requires
  the K-seed replay envelope + matched-prefix parity control
  (realized dump WAVs are stored, so parity is computable offline).
- Accepted: closed-loop EOS-override test remains the decisive Tier-0
  experiment if offline oracle is high; if offline oracle is low after
  parity, skip guard work and go to exposure-bias/conditioning routes.

## Q4 next experiments — ACCEPTED as the post-D2/D3 queue

1. Random-vector control GPU cell (completes decide69c gate) +
   CPU LOVPO/context/survival audit. Differential alignment survival
   across cells must be reported (paired common-sample + missing
   bounds) in the leg receipt.
2. Closed-loop 2x2 on ~50-100 premature-EOS utterances
   (EOS-override vs teacher-forced latent prefix -> free-run tail)
   distinguishes Tier-0 miscalibration vs exposure bias vs
   conditioning defect. TF-prefix machinery exists (tf_eos.py);
   entry assembly + smoke pending, gated on D2/D3 outcomes.

## Rejected / deferred

- "Reject layer-6 lock outright": rejected — preregistered rule was
  followed; the correct remedy is scope restriction + LOVPO evidence,
  not retroactive rule change (Neon agrees procedurally).
- Extra-tail statistic (p_over / non-blank tail mass) implementation:
  deferred until Part A shows over-generation as a live failure class;
  LAST controls + bounds tails cover detection meanwhile.

## Not verified by Neon (coordinator-verified instead)

Viterbi fix correctness (worker oracle + exact replica), decide69c
implementation (read locally), pin STIT verify API (import smoke on
worker), flow_net replay decode (worker smoke pending at D3).
