# Neon XHigh night reconciliation (2026-12-28/29)

Reviewer substitution (declared): the brief asked for AGY Helium XHigh.
This `agy` install does not recognise `helium-xhigh` ("Available models:
Gemini Neon (High/XHigh/Medium)"); verified selector used instead:
`gemini-4-neon-xhigh` (probe `NEON_XHIGH_OK`), `--mode plan`, no
`--effort`. Bundle: `NEON_BUNDLE_NIGHT.md` (5 files, 34,215 bytes, marker
confirmed). Answer: `NEON_NIGHT_ANSWER.md`. Verdicts: Q1 REVISE RANKING,
Q2 PREMISE STILL OPEN, Q3 S0 FAILS GATE AS QUEUED, Q4 E-B FIRST THEN
M0 vs D3-SUPERVISED; KILL D1 DOSE-FORM.

## Accepted (verified in source/data by coordinator)

- **S0 as queued was incomplete** (Q3.2): E0/E1 pair lacks the uninstalled
  baseline and the SDPA-fidelity gate. Fixed this window: E-PLAIN entry
  queued (`SA-N28-S0PAR-EPLAIN`, plain pinned evaluator, same args);
  parity readout will be 3-way (wav hashes, EOS traces, stop frames).
  Gate (iii) `max|(recomputed_w@v) − real_sdpa_out| < 1e-3` over 24 layers
  remains OWED — no existing tool records `v`/real-out pairs, so all S0
  cursor summaries stay PROVISIONAL until a fidelity probe is built and
  reviewed. Not queued around.
- **R1 k=4 control omission** (Q2.2): rates existed in JSON but not in the
  receipt table; extracted and published as R1 addendum. Outcome: PT k=4
  excess over control is +13.5pp (same as k=2), intervals overlap —
  NEG-06 downgraded to limited scope for PT; AR shows no excess at any k.
  Neon Q2.3 (22.2% vs 8.75% at k=2 is not literally zero) accepted.
- **D3 ranking** (Q1.1): `logit_null = 2·logit_cond − logit_guided`
  arithmetic verified from reported logits; null-cancellation in silence
  is a live, cheaply testable hypothesis. D1-over-D3 for *established*
  checkpoints was lamppost bias (SEQTRIM is prevention evidence in a
  69–97%-trail regime; AR donor already trimmed). D1 dose-form test
  KILLED per Q4 schema (reopen conditions recorded in PLAN §13.44).
- **Arabic gaps** (Q3.3): `ar_donor/R1.jsonl` byte-identity vs the written
  files and the trainer's `ipa` vs `ipa_g2p` field choice are owed CPU
  checks; arm-C drop stays PROVISIONAL until they close. `prompt_ipa`
  false-negative (guard defeat → prompt-selection leakage) accepted as a
  serving-hygiene hazard to fix in the evaluator, not an acoustic input.
- **Battery slices** (Q3.1): preserve panel lacks pause/quiet-coda slices;
  baselines are labelled as such in BATTERY_BASELINE.md. ≥3-seed rule for
  promotion gates recorded (current baseline: 2 seeds × 94 items).
- **dgx2 symmetric deployment**: NOT done tonight (owner reserve). Recorded
  as a known asymmetry; no dgx2 state is claimed. Budget figure
  230.859/380 is the dgx1 guard's reconciled reading (peer snapshot
  charged inside guard output), not a dgx1-only partial sum.

## Rejected / corrected with evidence

- **Q2 heading "premise reopened at k=4"**: rejected as stated. With
  controls printed, PT k=4 premature (0.722) vs complete (0.588) overlap
  and AR is equal (0.333 vs 0.343); no majority-truncation at any k.
  The defensible residue is the +13.5pp PT excess (inconclusive, n=18) —
  captured in the R1 addendum, not a reopening.
- **§0.2 KA split-hygiene alarm**: partially rejected. `ka_donor.jsonl`
  provenance is receipted (`ka_donor.receipt.json`: FLEURS ka_ge rev
  70bb2e84, CC-BY 4.0 RECORDED, builder `ka_donor_prep.py`, q/unmapped/
  duration exclusions itemised) — the 461 rows are a processed donor
  subset, not an unreceipted split sample. Residual owed item stands:
  FLEURS ka_ge raw is absent from the dgx1 cache, so VE1 remainder supply
  needs a fresh download + rebuild before any KA-VEL2 panel claim.
- **§0.3 "4 of 10 rows unaccounted"**: the pack has 10 ar rows but 6 unique
  CV ids (altA/altB variants share ids); all 6 unique ids were checked.
  The underlying R1.jsonl-identity point remains accepted above.

## Adopted order (PLAN §13.44)

E-B end_on_pause A/B (queued) → 0-GPU cond/null/guided decomposition on
existing captures (owed; needs per-frame cond/null traces that current
guided-only traces do not contain — instrumented capture after S0 gates)
→ M0 vs D3-supervised (BCE on `out_eos(z_guided)` at cfg=2, NOT a
parent-only anchor) → M1 reusing banked M0 → Arabic powered A/B gated on
CPU checks → fixed-Tv after spec re-review. D1 dose-form continuation
killed (reopen only if D3+M1 fail AND coda-safe trimming exists).
