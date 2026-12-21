# E4 harvest report — duration-weighted PT replay vs D3a (2026-12-21 night)

Design: `reviews/20261221_eosmech/EOS_MECH_RECEIPT.md` (E4 arm: matched
PT seconds, T3 share 41%->66%). Frozen judgement (HARVEST_CHECKLIST.md,
written before results): E4 adoption requires PT premature materially
below D3a on paired/judged items AND q/retention guardrails intact.

## Guardrails: PASS (no degradation)

Corrected readout v2 (`e4_corrected.json`, script sha c4cb7d42):
all dual gates pass (DE/ES/PT vs parent, both anchors, PV valid,
AR criterion). Pooled deltas vs parent, E4 vs D3a@3000:
DE -0.0003 vs -0.0009; ES +0.0005 vs -0.0021; PT +0.0053 vs -0.0023
(gate passes; CI overlaps D3a); PV valid -0.0085 vs -0.0022;
AR pooled PER 0.2578 vs 0.2658 (criterion PASS both).

AR probe 60-item panel (`e4_probe_tokens.jsonl`): q|k judged recall
.556 / AUC .898 / FA .036 vs D3a@3000 .556/.880/.055 -- acquisition
identical; ʕ|ħ retained (recall 1.0, FA 0.0).

Section-62 seed11 cell (`s62_extended.json`): D3a seed11 @3000 recall
.521 full / .547 extension-only; delta vs parent11 CI975 excludes
zero on both estimands -- the seed11 replica joins the seed23 PASS.

## Primary endpoint: PT premature-stop -- NOT materially reduced

EOS diagnose (`eosdiag_e4_receipt.json`, run_diagnose_s59.sh):
- pt11: E4 premature 0.2381 (5/21 judged) vs D3a 0.2800 (7/25);
  late 0.0952 vs 0.04; never 0.0 vs 0.04; caps-equiv 0.0952 vs 0.08.
- pv11: E4 premature 0.1579, late 0.4035, never 0.0 (judged 57) vs
  D3a premature 0.1525, late 0.4237, never 0.0339 (judged 59).
Net PT premature difference is 2 judged items; Wilson intervals
overlap widely (approx [0.11,0.45] vs [0.14,0.48]). The never-stop
class disappears in E4 (0/78 judged pooled vs 3/84 D3a) -- directional
only at these counts. PV late-stop (inherited) unchanged, consistent
with E1-E3 (backbone trajectory locus, head-swap null).

## Judgement

Frozen rule NOT met: duration-weighted PT replay does not materially
reduce PT premature-stop (0.238 vs 0.280, within noise), while all
guardrails hold. E4 is therefore NOT adopted over D3a as the step-4
candidate on EOS grounds; D3a-3000-natural remains the frozen recipe
basis. Promotion stays HALTED: EOS pathology gates fail on both arms
(premature >> 0.02 gate), caps8 leg pending (PV47S gens running).
Next EOS step per Neon #19 order: trajectory-level hypotheses beyond
replay composition (duration supervision/target-end-truth conditions
unfired; architectural temporal mechanisms) -- no repair mandate.

## Caps8 leg for D3a@3000 (completed 2026-12-21T22:50Z)

`caps8_count.py` over PV500{11,29} + PV47{47} + PV47S{53,59,61,67,71}
(token SEQSTEP5D3AAR-S23, suffix 3K-EMA): pooled 19/840 = 2.26%.
Standard 3-gen-seed panel: 4/180 pooled, each seed <=3/60 -- PASS.
8-seed leg (<=2.0%): FAIL at 2.26% (per-seed extra-seed counts
53:2, 59:5, 61:4, 67:3, 71:1 per 60). Promotion remains HALTED
on this leg as well as the EOS diagnose gates.

## Pending at writing

- Budget guard re-read; symmetric deploy of prefill files to dgx
  when idle (dgx2 deployed hash-verified).
