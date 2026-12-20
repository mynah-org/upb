# §58 Stage-0/1 EOS verdicts on SEQSTEP4AR-S23 — 2026-12-20

Dumps (GPU, PASS): PV seeds 11/29/47, PT seeds 11/29, AR seed 11
(panel_test8 / pt500 / ar500, head-silenced). Diagnose receipt:
`diagnose_receipt.json` (this dir). **Verdict EOS_PATHOLOGY**
(PROCEED-TO-REPAIR), prove PROVEN all regimes.

Per-regime judged tables (fit+replay splits):
- PV11 good 41.8%, late 47.3%, early 9.1%, never 1.8% (en late 11/13)
- PV29 good 44.4%, late 44.4%, early 3.7%, never 7.4%
- PV47 good 39.6%, late 52.8%, early 3.8%, never 3.8%
- PT11 good 34.8%, **early 43.5%**, late 17.4%, never 4.3%
- PT29 good 33.3%, **early 38.1%**, late 28.6%, never 0%
- AR11 good 82.8%, early 3.4%, late 6.9%, never 6.9% (healthiest)
Pooled unique: good 51.4%, late 29.9%, early 15.0%, never ~3%.

Classification: EOS head miscalibrated per regime in OPPOSITE
directions (PV late/caps-like vs PT premature) — caps mechanism is
real head drift, not donor trimming (falsified) and not seed variance
alone (all PV seeds late-heavy).

**Stage-1 refit (`fit_receipt.json` COMPLETE) → validate FAIL**
(`validate_receipt.json`): delta_good negative in every regime
(PV47 −0.30, PV11 −0.31 INCONCLUSIVE n=29<30, AR11 −0.63
INCONCLUSIVE n=19, PT11 Δ0.0 FAIL premature not significantly
reduced, PT29 Δ−0.10 FAIL). Single pooled head trades regimes off;
no export (no override, per §58). Derived head kept as diagnostic
artifact only (`eosdiag_step4ar/fit/head_refit.pt`, dgx2).

Consequence: caps gate expected to keep failing in Stage-2 arms
(read as guardrail); cumulative promotion remains blocked until a
caps mechanism passes its own gates. Stage-2 q-dose arms proceed as
DIAGNOSTIC_ONLY per §58 (Stage-0 classified; repair falsified).
