# SEQSTEP3TRIM25P-S47 paired readout — CPU only (2026-12-19)

Paired readout of SEQSTEP3TRIM25P-S47 (dgx; third-seed trimmed step-3,
25% prompt-aware pool): the step-3 fully-trimmed lineage (DE→ES→PT from
SEQTRIM-S47) with the prompt-aware 25% trimmed replay pool (728 pool
rows, 706 trainer-effective). Mirrors
`reviews/20261218_trim25pread/REPORT.md` §A (S11) / §B (S23)
table-for-table and gate-for-gate, with the DE gate-sensitivity
companion (deanomaly forms, plus the Neon Q3 catastrophic-loop count
of `reviews/20261218_neon11/` Q3) and the PV caps-by-generation-seed
split of `reviews/20261218_multiseedread/`. No GPU job queued; no
queue entry created or modified; no manual scoring (every recognition
file used here was produced by a queue entry and read here — §0; the
single allowed wait-check is recorded there). All analysis Python ran
on dgx via `~/fable-upb-staging/cpu.sh` (the `$STAGE` root; the
`$STAGE` alias is unset there) after `cd ~/upb && . standalone/env.sh`.
Cross-worker references (DEACQ-S47 DE/PV, SEQSTEP3TRIM25P-S23 DE/PT/PV,
PTACQ-S11 / PTFS0-S11 PT; all on dgx2) were copied dgx2→dgx
hash-verified at source, locally, and on dgx (§0), so every number
below is bit-identical to running it natively on dgx2. Native dgx arms
(SEQSTEP3TRIM25P-S47, SEQTRIM-S47, SEQSTEP3TRIM25P-S11) were read in
place through symlinks in a scratch mirror at identical relative
paths. Worker writes were scratch only
(`/tmp/trim25ps47read20261219/` on dgx; left in place for
reproducibility). Scripts copied to scratch were SHA-256-verified
identical to the local copies (§Appendix). Deliverables in this dir:
this report; scripts `analyze_trim17pread.py` (verbatim copy of
`reviews/20261218_trim25pread/analyze_trim17pread.py`), `caps_typea.py`
/ `make_panels.py` / `contrast_export.py` / `calib_de_cx.json` /
`calib_codec_de_cx.json` (verbatim copies), `de_gate_sensitivity.py`
(adapted: s47 arms/contrasts, forms verbatim),
`pv_caps_by_seed.py` (adapted: s47 arms), `spec_s47.json` /
`spec_caps.json`; outputs under `A/` (SEQSTEP3TRIM25P-S47):
`summary.json`, `unpaired.csv`, `paired_de/es/pt/pv.csv`,
`telemetry_rows.csv`, `caps.csv` (Type-A), `paired_stit_A.json`
(STIT copy), `de_gate_trim25ps47_s47.json`,
`de_gate_sensitivity.csv`, `de_anomaly_target.csv`,
`pvseed_trim25ps47_s47.json`, `pv_per_seed_arm.csv`,
`pv_per_seed_language.csv`, `pv_capped_items_by_seed.csv`,
`pv_item_caps_matrix.csv`, `pv_per_validation.csv`, ç apply JSONs and
gen summary.

**Status: PROVISIONAL.** Single seed-47 chain (train seed 47;
generation seeds 11/29 on PV as in every readout of this family),
preregistered panels (§53–§55; §37-family bounds are the
preregistered gate form for this family, applied to step 3 by analogy
as in the prior step-3 readouts). Headline answer, stated up front:

- **At s47 every gated leg passes as written** — DE gated retention
  vs parent PASS (+0.0065, CI-upper +0.0186 own / +0.0185 STIT) and
  cumulatively vs the step-0 anchor PASS on the gated form
  (+0.0074, CI-upper +0.0197 own / +0.0194 STIT; margin ≤0.0007 —
  the thinnest gated margin in this family, §A2.1), ES paired PASS
  (−0.0011) and ES absolute PASS on both forms (pooled 0.0886 /
  mean-utt 0.0917 ≤ 0.095), PT §39-form PASS (mean-utt 0.2236, caps
  0), PV macro vs parent PASS (CI-upper +0.0128 own / +0.0133 STIT
  ≤ +0.020 — despite the parent itself being CI-upper FAIL-form at
  step 2, §A4), PV caps PASS pooled (2) and per-seed (0@11 + 2@29),
  ç recall PASS both rules (224/226). **Third-seed verdict on the
  25% trimmed step-3 package: passes fully at s47 and s23, fails
  the ES absolute leg only at s11 — 2 of 3 seeds full-package PASS,
  no seed-general claim follows** (§B).

## 0. Scoring state, cross-copy hashes

Label-only queue reads from dgx `~/upb-runtime/queues/standalone.json`
(first read 2026-12-19 03:55 UTC; `date -u` on dgx and dgx2 agreed):

- **SEQSTEP3TRIM25P-S47 (dgx): all 9 entries PASS** —
  `SA-E1-DGX-SEQSTEP3TRIM25P-47-TRAIN` 03:26:59Z→03:37:55Z,
  DE500-GEN →03:41:12Z, DE500-SCORE →03:43:58Z, ES500-GEN →03:46:55Z,
  ES500-SCORE →03:49:31Z, PT500-GEN →03:52:54Z, PT500-SCORE →03:55:47Z,
  PV500-GEN →03:59:27Z, PV500-SCORE →04:01:40Z.
- At readout start PT500-SCORE was running (started 03:52:55Z;
  `.score.lock` + staged recognition present, no `recognition.json`)
  and the PV500-EMA directory did not yet exist. The single allowed
  wait-check (one 540 s sleep, ≤600 s bound, read at 04:04:31Z)
  found PT500-SCORE and PV500-GEN/SCORE **PASS** with
  `recognition.json` + `recognition.complete` present for both — no
  manual scoring, no generation repeated, no further polling.

DE/ES/PT recognition docs are COMPLETE; PV docs are PARTIAL in the
usual hi/rw/yo-invalid form (all baselines likewise). Every native
recognition file read here carries its `recognition.complete` marker
(verified this pass on dgx for all native dgx arms and on dgx2 for
every copied reference, including the sources of every copied file
below); the family analyzer's `missing` list is empty
(`A/summary.json`).

Recognition SHA-256 on dgx this pass: candidate DE `1e8e2fd4…`, ES
`55606941…`, PT `d805af49…`, PV `cb5f03ad…`; parent SEQTRIM-S47 DE
`aed20f56…`, ES `61007af9…`, PV `bc61b271…` (each matching the values
on record in `reviews/20261219_trim47read/REPORT.md` §0); TRIM25P-S11
DE `e9b34c04…`, PT `e38c1742…`, PV `577dddca…`.

Cross-copy hashes (SHA-256, identical at dgx2 source / local staging
`/tmp/trim25ps47xfer/` / dgx scratch mirror destination): DEACQ-S47 DE
`db67821fad1d4408a48a53fa028ca3e4c42f5b8342bad2ccdfef284df28c44f3`,
DEACQ-S47 PV
`acd2141a36ff225f5b654cb8def9f3d4d5b73520aaaa5ff37a8401eee062a4da`
(each matching trim47read §0); SEQSTEP3TRIM25P-S23 DE
`ae0293eaf57bed490f6d21a0792de8765469764c380e15735772b1f552e2d13d`,
PT `ff07aa27ae0ed201a9d34c7fd5c6a9e85fbc37e2a8b11414cdfcc0498762fc8d`,
PV `1e8689f67b2d799a477bd4dd599dfba652f188a3de5007122258981b83b03447`
(each matching trim25pread §0); PTACQ-S11 PT
`3e1182ff4fbedb61c726d05f25e70851209a5748eb042b8fda1a5af335b1d6d7`,
PTFS0-S11 PT
`dfa59ad074dd62b820cb87a991c01daf7cdb9d200d78fafc655120bdfea0f30b`
(each matching the values on record in trim25pread §0).

Manifests hashed **in place** on dgx this pass: 25% trimmed pool
`staging-trim25p/replay_dees_trim25p.jsonl` (728 lines)
`e7d8108674886dbb22687e11297fae1bfcf8ad428cf2d4e4de6a24f05e2901da`,
trimmed PT donor `staging-trim4/pt_dose/R1.jsonl` (196 lines)
`42e17ef4e82f9b7573b8c7bba82e998ced912f40682ce591b6a2f3fb6eeebb18` —
each identical to the arm config's `manifests_sha256` (§A1) and to
the hashes recorded in trim25pread §0.

---

# A. SEQSTEP3TRIM25P-S47 — step-3, trimmed PT donor + prompt-aware 25% trimmed replay (dgx, §55)

Arm: third cumulative step DE→ES→PT from the trimmed step-2 parent
SEQTRIM-S47 (parent sha `cd9bcf1c…`), λ_vel=1.0 recipe, PT donor
**trimmed**, replay = the prompt-aware 25% compressed trimmed
DE+ES+PV pool (`staging-trim25p/replay_dees_trim25p.jsonl`, identical
pool file to the s11/s23 arms). Contrasts: retention vs step-2 parent
SEQTRIM-S47; cumulative anti-ratchet anchor DEACQ-S47 (step-0) for DE
per §53; PT vs §39 floor/FS0, vs PTACQ direct, and vs
SEQSTEP3TRIM25P-S11/-S23 PT levels (tasked; no STEP3TRIM2-S47
full-pool arm exists — §A1); PV vs SEQTRIM-S47 parent (primary), vs
DEACQ-S47 (descriptive cumulative), vs SEQSTEP3TRIM25P-S11/-S23
(descriptive cross-seed).

## A1. Config verify (from `SEQSTEP3TRIM25P-S47/train/config.json`, this run)

| field | TRIM25P-S47 actual | expected (tasking; s11/s23 TRIM25P) |
|---|---|---|
| parent | `SEQTRIM-S47/train/checkpoint_000500.pt`, EMA, sha **`cd9bcf1c…`** (full `cd9bcf1cbde0c0ffb16b5c41ab3ad89f38fe016c1c50e3ccb591d7896137d7da`, config-read) | SEQTRIM-S47 `cd9bcf1c…` ✓ |
| `replay_rows` (trainer-effective) | **706** | 706 ✓ |
| `replay_rows_by_language` | cs85 **de121** en82 **es60** hi71 it93 sw90 xh18 yo86 | de121 / es60 ✓ |
| pool file | `staging-trim25p/replay_dees_trim25p.jsonl`, **728 lines**, sha **`e7d81086…`** (hashed in place, §0) | `e7d81086` ✓ |
| `dropped_prompt` | **[2, 0, 22, 0]** (728 − 22 = 706 ✓) | 22 ✓ |
| `donor_rows` / language | **194** / pt | 194 / pt ✓ |
| donor manifest | `staging-trim4/pt_dose/R1.jsonl` (196 lines), sha **`42e17ef4…`** (hashed in place) | `42e17ef4` ✓ |
| `donor_seconds` | **2820.604** | 2820.604 ✓ |
| λ_vel / null / eos / z | 1.0 / 0.0 / 0.01 / 0.0 | ✓ |
| share / seed / steps | 0.25 / 47 / 500 | ✓ |

All tasked config values verify exactly, including the parent sha.
Trainer-effective counts are identical to s11/s23 (706; de 121, es
60), as expected for the same pool file. **No full-pool
STEP3TRIM2-S47 arm exists** (no `SEQSTEP3TRIM2-S47*` tree on either
worker — verified this pass), so unlike s11/s23 there is **no
single-variable compression contrast at s47**: §§A2–A5's
cross-seed contrasts vs TRIM25P-S11/-S23 are descriptive levels, not
a compression treatment effect. Telemetry (context, MEASURED): late
(step ≥50) median `anchor_vel_weighted_ratio` 0.01129 (TRIM25P-S47)
vs 0.01087 (TRIM47 parent) — same λ, near-identical realised ratio
on this seed (contrast s11: 0.00950 vs 0.00781; s23: 0.01255 vs
0.00896).

## A2. Paired retention vs step-2 parent + cumulative anchor (§53 anti-ratchet)

| panel | contrast | TRIM25P mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (own boot, 20000) | STIT CI | caps TRIM25P/base |
|---|---|---|---|---|---|---|
| DE500 | vs SEQTRIM-S47 (step-2 parent) | 0.0933 (0.0899) | 0.0869 (0.0830) | **+0.0065 [−0.0037, +0.0186]** | +0.0065 [−0.0038, +0.0185], sign p = 1.0 | 5 / 4 |
| DE500 | vs DEACQ-S47 (step-0 anchor) | 0.0933 (0.0899) | 0.0859 (0.0804) | **+0.0074 [−0.0032, +0.0197]** | +0.0074 [−0.0033, +0.0194], sign p = 0.52 | 5 / 3 |
| DE500 | vs SEQSTEP3TRIM25P-S11 (cross-seed, descriptive) | 0.0933 (0.0899) | 0.0894 (0.0844) | +0.0039 [−0.0077, +0.0171] | +0.0039 [−0.0077, +0.0174] | 5 / 3 |
| DE500 | vs SEQSTEP3TRIM25P-S23 (cross-seed, descriptive) | 0.0933 (0.0899) | 0.0908 (0.0841) | +0.0025 [−0.0082, +0.0147] | +0.0025 [−0.0081, +0.0150] | 5 / 6 |
| ES500 | vs SEQTRIM-S47 (step-2 parent) | 0.0917 (0.0886) | 0.0928 (0.0901) | **−0.0011 [−0.0077, +0.0058]** | −0.0011 [−0.0078, +0.0054] | 0 / 0 |

Units 100, coverage 1.000 throughout. Reading (MEASURED):

- **DE retention vs parent: PASS on the preregistered mean-utterance
  gated form** — point +0.0065 ≤ +0.015, CI-upper +0.0186 (own) /
  +0.0185 (STIT) ≤ +0.020 (margins 0.0014 / 0.0015; sign p = 1.0;
  W/T/B better/tied/worse 41/19/40). The cumulative step-0 anchor
  contrast also passes on the gated form: +0.0074, CI-upper +0.0197
  own / +0.0194 STIT / +0.0193 (sensitivity script) — **margin
  0.0003–0.0007, the thinnest gated margin in this family**; the
  pooled analog does *not* pass its analog bound (+0.0095,
  CI-upper +0.0226, §A2.1). Both gated CIs straddle 0 — retention
  within bounds, not equivalence. The gated-form CIs from the three
  bootstraps (own 20,000, STIT 10,000, sensitivity 20,000) agree to
  ≤0.0004, so the form verdict is not a bootstrap-seed artefact;
  it is, however, at single-seed generation-noise scale — the
  verdict stands as written, a seed-general claim does not follow
  (§A6).
- **ES retention vs parent: PASS** on the paired analog bound
  (point −0.0011, CI-upper +0.0058 own / +0.0054 STIT). **ES
  absolute level passes both forms**: pooled 0.0886 (margin 0.0064)
  / mean-utt 0.0917 (margin 0.0033) ≤ 0.095 — the candidate sits
  *below* its parent on both forms (parent pooled 0.0901 / mean
  0.0928, trim47read §A3). Unlike s11 (ES absolute FAIL both),
  neither ES form binds at s47.
- DE caps 5/100 vs TRIM47 4, DEACQ47 3, TRIM25P-S11 3, TRIM25P-S23 6
  — item-count level, all v2 Type-A HIGH (§A5). ES caps 0/100.

### A2.1 DE gate-form sensitivity (non-gating analogs) + the anomaly item + Q3 loop count

The gated mean-utterance form **stands as written** above. Per the
Neon Q3 companion (deanomaly / trim2s23prop17 §A2.1 conventions,
B=20,000, seed 20261218; `A/de_gate_sensitivity.csv`), pooled /
trimmed / winsorized / clipped forms are **labelled non-gating
analogs**, reported as sensitivity context only:

| contrast | form | point Δ | 95% CI | analog reading |
|---|---|---|---|---|
| vs SEQTRIM-S47 parent | **mean-utt (preregistered, gated)** | **+0.0065** | [−0.0036, +0.0183] | **PASS (gated)** |
| vs SEQTRIM-S47 parent | pooled (1071 vs 989 edits / 11918) | +0.0069 | [−0.0031, +0.0200] | pass-analog (at bound) |
| vs SEQTRIM-S47 parent | trimmed 5% / winsorized 5% / clip@1.0 | +0.0024 / +0.0031 / +0.0065 | CI-up +0.0104 / +0.0139 / +0.0183 | pass-analog |
| vs SEQTRIM-S47 parent | mean-utt excl. target (n=99, LOO) | +0.0080 | [−0.0019, +0.0201] | sensitivity only |
| vs DEACQ-S47 anchor | **mean-utt (preregistered, gated)** | **+0.0074** | [−0.0032, +0.0193] | **PASS (gated, margin 0.0007)** |
| vs DEACQ-S47 anchor | pooled | +0.0095 | [−0.0009, +0.0226] | **fail-analog (non-gating)** |
| vs DEACQ-S47 anchor | winsorized 5% / trimmed 5% | +0.0046 / +0.0034 | CI-up +0.0139 / +0.0114 | pass-analog |
| vs DEACQ-S47 anchor | mean-utt excl. target (n=99, LOO) | +0.0096 | [+0.0001, +0.0215] | sensitivity only |

Every robustified form (trimmed/winsorized/clipped) passes its
analog bound on both contrasts; the cumulative margin is carried
partly by the anomaly item in the candidate's favour (below).
The s47 anomaly item `de__5283_4428_000564` (14 phones) reads
**PER 0.0714** (1 edit, hyp 14 phones, 24 frames, not capped) in
TRIM25P-S47 — the lowest of any arm read here — vs 0.2143 in
TRIM47, 0.2857 in DEACQ-S47, and 0.2143 in both TRIM25P-S11/-S23
(`A/de_anomaly_target.csv`, MEASURED); excluding it *worsens* the
cumulative Δ (+0.0096, CI-up +0.0215 — LOO sensitivity only, not
gating). Panel loop counts in the candidate are **PER>1 units 0,
hyp_len>2×ref_len units 0, and Neon-Q3 catastrophic loops
(`not hit_max_frames AND (PER>1 OR hyp_len>2×ref_len)`) 0** — the
Q3 count is computed explicitly in
`A/de_gate_trim25ps47_s47.json` (`n_catastrophic_Q3_panel`); as a
definition check it correctly reads **1** for SEQSTEP3TRIM2-S11
(the same item, PER 3.143, hyp 58, 124 frames, not capped) and 0
for every other DE arm read here. The largest single-unit
deterioration vs the parent is `de__5324_3957_000547` (+0.389;
candidate PER 0.463, 69 edits/149 ref, vs parent 0.074 — 0.0039 of
the +0.0065 mean Δ; the same item caps in the parent at PER 0.074).
The gated-form CIs from this sensitivity script agree with the
family analyzer's to ≤0.0004 (bootstrap seed/method only). The
non-gating analogs change no verdict: the gated form passes on its
own on both contrasts, and the pooled-analog failure on the
cumulative contrast is recorded here as sensitivity context, not
promoted to a gate.

## A3. PT acquisition (vs floor/FS0, vs direct, vs s11/s23 TRIM25P levels)

TRIM25P-S47 PT500: pooled PER **0.2211**, mean-utterance **0.2236**,
caps **0/100**, valid, COMPLETE. References measured here on native /
hash-verified copy files: PTACQ-S11 direct pooled 0.2255 / mean-utt
0.2268, caps 1; PTFS0-S11 control pooled 0.3654 / mean-utt 0.3640,
caps 3; SEQSTEP3TRIM25P-S11 pooled 0.2223 / mean-utt 0.2239, caps 0;
SEQSTEP3TRIM25P-S23 pooled 0.2312 / mean-utt 0.2331, caps 0;
real-speech floor **0.223–0.229** from §39's statement (underlying
receipt not re-derived here — NOT verified beyond §39; PTACQ's
measured 0.2255 on the same panel is corroboration, not the floor
itself).

| contrast (paired, 100/100, coverage 1.000) | Δ mean PER 95% CI (own) | STIT CI | caps TRIM25P-S47/ref |
|---|---|---|---|
| vs PTACQ11 direct reference | **−0.0033 [−0.0163, +0.0087]** | −0.0033 [−0.0164, +0.0089] | 0 / 1 |
| vs PTFS0 control | **−0.1404 [−0.1581, −0.1227]** | −0.1404 [−0.1585, −0.1223] | 0 / 3 |
| vs SEQSTEP3TRIM25P-S11 (cross-seed level, descriptive) | **−0.0004 [−0.0124, +0.0121]** | −0.0004 [−0.0124, +0.0119] | 0 / 0 |
| vs SEQSTEP3TRIM25P-S23 (cross-seed level, descriptive) | **−0.0095 [−0.0192, +0.0002]** | −0.0095 [−0.0191, +0.0003] | 0 / 0 |

Reading (MEASURED):

- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  mean-utt 0.2236 ≤ 0.223+0.05 = 0.273 (margin 0.0494; pooled margin
  0.0519 — the candidate point sits at the low end of the stated
  floor range itself, nominally the lowest PT mean-utt of the three
  TRIM25P seeds). Paired vs FS0 CI entirely below 0 (−0.1404) ✓.
  Caps 0/100 (all three TRIM25P seeds).
- **PT levels across seeds:** vs TRIM25P-S11 −0.0004 ∋ 0 (parity in
  point terms; levels 0.2236 vs 0.2239 mean-utt); vs TRIM25P-S23
  −0.0095 with CI just including 0 at its upper end on both
  bootstraps (no superiority claim). Vs PTACQ direct −0.0033 ∋ 0.
  PT acquisition to direct level is retained in point terms on the
  706-row replay pool at this seed, with 0 caps.

## A4. PV panel vs parent, vs anchor, cross-seed (macro + caps)

| contrast | macro Δ (own stratified) | STIT pooled-valid | caps valid TRIM25P-S47/base | caps all TRIM25P-S47/base |
|---|---|---|---|---|
| vs SEQTRIM-S47 (step-2 parent, valid 0) | **−0.0022**, CI-up **+0.0128** [−0.0171, +0.0128] | −0.0022 [−0.0180, +0.0133] | **2 / 0** | 10 / 8 |
| vs DEACQ-S47 (step-0 anchor, valid 0, descriptive) | +0.0053, CI-up +0.0168 [−0.0060, +0.0168] | +0.0053 [−0.0064, +0.0172] | 2 / 0 | 10 / 2 |
| vs SEQSTEP3TRIM25P-S11 (cross-seed, valid 3, descriptive) | +0.0129, CI-up +0.0251 [+0.0009, +0.0251] | +0.0129 [+0.0009, +0.0254] | 2 / 3 | 10 / 8 |
| vs SEQSTEP3TRIM25P-S23 (cross-seed, valid 2, descriptive) | +0.0011, CI-up +0.0129 [−0.0105, +0.0129] | +0.0011 [−0.0112, +0.0135] | 2 / 2 | 10 / 12 |

Per-language valid Δ vs TRIM47 (12 units each, own boot): cs
−0.0114, en +0.0114, it −0.0007, sw **−0.0289** [−0.0613, +0.0040],
xh +0.0188; STIT sw −0.0289 [−0.0670, +0.0092] — every
per-language interval straddles 0 on both methods (the sw point is
the largest in magnitude and *negative* vs parent; largest positive
contributor is xh +0.0188 ∋ 0). Reading (MEASURED):

- **PV macro PER vs parent: PASS on the bound form.** CI-upper
  +0.0128 (own stratified) / +0.0133 (STIT pooled-valid) ≤ +0.020
  (margins 0.0072 / 0.0067), point −0.0022 inside with CI ∋ 0.
  **Parent context (tasked):** the parent SEQTRIM-S47 itself was
  CI-upper FAIL-form at step 2 (trim47read §A4: vs DEACQ-S47 macro
  +0.0074, CI-upper +0.0215 own / +0.0227 STIT, sw-driven +0.0531
  at 12 units). The candidate therefore passes *vs that parent* at
  parity (−0.0022 ∋ 0) with the sw contribution reversed in sign
  vs parent (−0.0289 ∋ 0 — the step-2 sw elevation does not grow
  at step 3 relative to the parent). Descriptively the
  candidate-vs-anchor cumulative contrast also passes its analog
  form (+0.0053, CI-up +0.0168 ∋ 0).
- **Absolute PV levels (both forms reported, per tasking).**
  Mean-utterance paired macro (estimator of the gated Δ above):
  candidate − parent −0.0022. Pooled-form valid macros (mean over
  the 5 valid languages of corpus PER, from `A/unpaired.csv`):
  candidate **0.2477** (cs 0.2220, en 0.2104, it 0.1810, sw 0.2686,
  xh 0.3567), parent TRIM47 **0.2459**, anchor DEACQ47 **0.2403** —
  i.e. in pooled-level terms the candidate sits +0.0018 above its
  parent and +0.0075 above the step-0 anchor (different estimator
  from the gated paired Δ; both straddle-0 contexts, neither is a
  gate). Cross-seed pooled macros: TRIM25P-S11 0.2341, TRIM25P-S23
  0.2452 — the s47 candidate's absolute macro is nominally the
  highest of the three TRIM25P seeds (descriptive level; the
  vs-S11 paired Δ +0.0129 just excludes 0 on both bootstraps, the
  vs-S23 Δ +0.0011 ∋ 0). The sw pooled level tells the same
  two-step story in levels: anchor 0.2447 → parent 0.2939 → candidate
  0.2686 (candidate between anchor and parent; vs-parent improvement
  in point terms, vs-anchor elevation retained in level terms —
  both paired Δs straddle 0 per-language here, unlike trim47read's
  step-2 sw interval which excluded 0 on both forms).
- **Caps: PASS on every form** (§A4.1). Pooled over the preserve's
  two generation seeds, valid caps **2** (en 1, it 1) vs TRIM47
  parent 0, DEACQ47 0, TRIM25P-S11 3, TRIM25P-S23 2 — under the ≤3
  form with margin 1.

### A4.1 PV caps by generation seed (preserve seeds 11+29)

Preserve PV500 items carry generation seeds 11 and 29 (94
items/seed: 60 valid + 34 invalid; item sets and ordered lists
identical across seeds within every arm — MEASURED,
`A/pvseed_trim25ps47_s47.json`; valid languages = {cs,en,it,sw,xh}
in all five sources; condition `upb_true_cfg2` throughout). Per-seed
valid caps (MEASURED; `A/pv_per_seed_arm.csv`):

| arm | seed 11 valid caps | seed 29 valid caps | pooled (11+29) | seed-11 caps by lang | seed-29 caps by lang |
|---|---|---|---|---|---|
| **SEQSTEP3TRIM25P-S47 (candidate)** | **0/60** | **2/60** | **2/120** | — | en 1, it 1 |
| SEQTRIM-S47 (parent) | 0/60 | 0/60 | 0/120 | — | — |
| DEACQ-S47 (anchor) | 0/60 | 0/60 | 0/120 | — | — |
| SEQSTEP3TRIM25P-S11 (cross-seed ref) | 2/60 | 1/60 | 3/120 | it 2 | en 1 |
| SEQSTEP3TRIM25P-S23 (cross-seed ref) | 1/60 | 1/60 | 2/120 | it 1 | sw 1 |

Candidate detail: both valid caps occur at generation **seed 29**
only — `en__5952076577037505884` (PER 0.337, 240 frames) and
`it__6379_5411_000051` (PER 0.124, 240 frames); both v2 Type-A
`A_silent` HIGH (§A5); no valid item caps at both seeds. (The it
item is the same item that caps at seed 11 in both TRIM25P-S11 and
TRIM25P-S23.) Exact McNemar seed11-vs-29 on valid caps (candidate):
0 vs 2 discordant, p = 0.5 — no seed effect resolvable at these
counts (`A/pvseed_trim25ps47_s47.json`). Pooled valid rate 2/120 =
1.67%, Wilson 95% CI [0.46%, 5.87%] (precision summary only;
items×seeds are not independent draws, per multiseedread's caveat).
Per-seed PER macros were validated exactly against each file's
`by_condition_language` pooled-seed PER (max abs diff **0.0** over
all arm×language cells, `A/pv_per_validation.csv`); per-seed macros
(descriptive; candidate 0.2461@11 / 0.2494@29 vs TRIM47 0.2420@11 /
0.2498@29) are not gated here — no per-seed paired PER test was
tasked or run.

**Caps verdict, both forms:** the historical pooled form (≤3 valid
caps over the preserve) passes at 2 (margin 1), and the per-seed
form ("≤3 seed29-form"; max ≤3 per seed) also passes — seed 29 =
**2** (margin 1) and seed 11 = 0. Contrast the parent and anchor at
0 pooled (trim47read §A4: parent valid caps 0@11 + 0@29 — confirmed
here from the same files). On this arm the pooled form has margin
1: a ±1-item generation-noise swing would put it at the bound, so
no seed-general caps claim beyond the form verdicts follows (§B).

## A5. ç recall on DE500 wavs + Type-A caps

Same chain as trim25pread §A5 (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` (coverage 296/296: 226 ç + 70 x;
89/100 files ok, 11 no-token) → `identity_calib.py apply
--one-vs-rest`, both calibrations). Recall only is gated at n=226 ç
(x FA at n=70 reported as counts, no verdict, per cxreview):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **TRIM25P-S47** | real −3.8497 | **224/226** | **0.9912 PASS** | 2/70 |
| **TRIM25P-S47** | codec −3.7168 | **224/226** | **0.9912 PASS** | 2/70 |
| SEQSTEP3TRIM25P-S11 (reference, trim25pread §A5) | real / codec | 225/226, 225/226 | 0.9956 | 1/70, 1/70 |
| SEQSTEP3TRIM25P-S23 (reference, trim25pread §B5) | real / codec | 226/226, 226/226 | 1.0000 | 2/70, 1/70 |

**ç recall PASS (≥0.95) under both rules**, two tokens under the
full denominator (identical counts under both calibrations) — the
acquired ich-Laut survives three steps on the 25% trimmed pool at
seed 47. (The §A2.1 anomaly item reads PER 0.0714 in this arm with
Q3 loop count 0, so the recall leg is not carried by that unit
either way; it is a selected-token measurement.)

Type-A (`A/caps.csv`, v2 rule): TRIM25P-S47 DE caps **5/5** v2
Type-A `A_silent` HIGH (trails 6.5–10.5 s, PERs 0.068–0.254); ES 0
caps; PT 0 caps; PV valid caps **2/2** v2 Type-A `A_silent` HIGH
(en PER 0.337 trail 13.6 s; it PER 0.124 trail 7.3 s — both at
240 frames); invalid-language PV caps (yo 8 LOW: 3 v2 Type-A, 5 v2
B `incomplete_scattered`). References re-classified here:
SEQTRIM-S47 PV valid caps 0 (8 yo LOW), DE caps 4/4 v2 Type-A HIGH
— compression changes the cap *count* and distribution, not the
cap *type* (silent-after-completion EOS-margin failures
throughout).

## A6. Verdict — s47 (does the 25% pool hold at step 3 on this seed?)

| §49/§37-analog quantity | s47 result (this readout) | bound | verdict |
|---|---|---|---|
| DE retention vs SEQTRIM-S47 parent (gated mean-utt form) | +0.0065, CI-up +0.0186 (STIT +0.0185) | point ≤+0.015, CI-up ≤+0.020 | **PASS (margin 0.0014)** |
| DE cumulative vs DEACQ-S47 anchor (gated form) | +0.0074, CI-up +0.0197 (STIT +0.0194) | same analog | **PASS-form (margin 0.0003 own)** |
| DE pooled/winsorized analogs (non-gating) | pooled +0.0069 CI-up +0.0200 (vs parent); pooled vs anchor +0.0095 CI-up +0.0226; wins5 vs anchor +0.0046 CI-up +0.0139 | analog form | pass-analog vs parent; **fail-analog pooled vs anchor** (context only) |
| DE catastrophic loops (Neon Q3) | **0** (also PER>1: 0, hyp>2×ref: 0) | 0 = PASS-form | **PASS-form** |
| ES retention vs SEQTRIM-S47 parent | −0.0011, CI-up +0.0058 | same analog | **PASS** |
| ES absolute PER | pooled 0.0886 / mean 0.0917 | ≤0.095 both forms | **PASS (both forms)** |
| PT acquisition | 0.2236 mean-utt; within 0.05 of floor ✓; vs FS0 −0.1404 CI<0 ✓; vs PTACQ −0.0033 ∋0; vs S11 −0.0004 ∋0; vs S23 −0.0095 ∋0 | §39 gate form | **PASS** (caps 0) |
| PV macro vs SEQTRIM-S47 parent | −0.0022, CI-up +0.0128 (STIT +0.0133) | CI-up ≤ +0.020 | **PASS** |
| PV caps valid-only, pooled (seeds 11+29) | **2** (TRIM47 0; anchor 0; S11 3; S23 2) | ≤3 | **PASS** |
| PV caps valid-only, per generation seed | **0@11 + 2@29** | ≤3 per seed (seed29-form) | **PASS both seeds** |
| ç recall (DE500) | 224/226 both rules | ≥0.95 | **PASS** |

**Answer for s47: yes, as written on this seed — every gated leg
passes.** The PT donor is trimmed and the replay pool is compressed
to 706 effective rows (§A1); on this chain the 706-row pool retains
DE on the gated form against both parent (margin 0.0014) and
step-0 anchor (margin 0.0003 own / 0.0006 STIT — the thinnest
gated margin in the family; the pooled analog fails its analog
bound vs the anchor, §A2.1), retains ES paired and absolute on
both forms (candidate below parent on both estimators), acquires
PT to direct level with 0 caps at no measurable PER cost vs
PTACQ (−0.0033 ∋ 0), TRIM25P-S11 (−0.0004 ∋ 0) or TRIM25P-S23
(−0.0095 ∋ 0 just), keeps ç at 224/226 under both rules, and
passes PV macro and PV caps on every form (2 pooled; 0@11 + 2@29 —
vs the parent's 0, whose own step-2 PV macro was FAIL-form;
candidate macro −0.0022 vs parent with absolute pooled macro
0.2477, §A4). Evidence class: MEASURED paired contrasts on this
single s47 chain (own bootstrap 20,000; STIT cross-check 10,000
agreeing to ≤0.0013 on every gated CI-upper; DE sensitivity
20,000). Scope: (i) the DE cumulative margin (0.0003) and DE
parent margin (0.0014) are single-chain, single-panel quantities
at generation-noise scale — form verdicts stand as written,
seed-general claims do not follow; (ii) every parity statement is
within-bounds retention (CIs straddle 0), equivalence established
nowhere; (iii) no full-pool STEP3TRIM2-S47 comparator exists, so
no compression treatment effect is estimated at this seed;
(iv) §39 nasal-cell block and §49 diagnostic label unchanged — no
promotion follows from this readout alone.

---

# B. Cross-seed verdict — does the 25% trimmed pool hold at step 3?

| §49/§37-analog quantity | TRIM25P s11 (trim25pread §A) | TRIM25P s23 (trim25pread §B) | TRIM25P s47 (this readout §A) | TRIM17P s11 (prior) | TRIM17P s23 (prior) | STEP3TRIM2 full s11 (prior) | STEP3TRIM2 full s23 (prior) |
|---|---|---|---|---|---|---|---|
| DE retention vs parent (gated) | **PASS** +0.0037/+0.0122 | **PASS** +0.0069/+0.0179 | **PASS** +0.0065/+0.0186 | PASS thin | **FAIL** +0.0120/+0.0302 | **FAIL** (1 Q3 loop) | PASS +0.0007/+0.0098 |
| DE cumulative vs step-0 anchor (gated) | PASS +0.0059/+0.0133 | PASS +0.0042/+0.0139 | **PASS-form** +0.0074/+0.0197 (margin 0.0003) | — | — | — | — |
| ES paired retention | **PASS** +0.0007/+0.0094 | **PASS** −0.0044/+0.0043 | **PASS** −0.0011/+0.0058 | PASS | PASS-analog | PASS-analog | PASS-analog |
| ES absolute PER (≤0.095 both) | **FAIL both** 0.0955/0.0982 | **PASS both** 0.0889/0.0922 | **PASS both** 0.0886/0.0917 | PASS both | **FAIL both** | PASS both | **FAIL both** |
| PT §39-form | **PASS** 0.2239, caps 0 | **PASS** 0.2331, caps 0 | **PASS** 0.2236, caps 0 | PASS, caps 0 | PASS, caps 1 | PASS, caps 0 | PASS, caps 0 |
| PV macro vs parent (CI-up ≤+0.020) | **PASS** −0.0003/+0.0102 | **PASS** +0.0061/+0.0171 | **PASS** −0.0022/+0.0128 | **FAIL** +0.0239 | PASS +0.0145 | PASS +0.0099 | PASS +0.0125 |
| PV caps pooled (≤3) | **3 PASS-at-bound** | **2 PASS** | **2 PASS** | 1 PASS | 2 PASS | 3 PASS-at-bound | **4 FAIL** |
| PV caps per-seed (≤3/seed) | **2@11+1@29 PASS** | **1@11+1@29 PASS** | **0@11+2@29 PASS** | PASS | PASS | 0@11+3@29 PASS-at-bound | 0@11+4@29 **FAIL** |
| ç recall (both rules) | **225/226 PASS** | **226/226 PASS** | **224/226 PASS** | 224/226 PASS | 225/226 PASS | 225/226 PASS | 224/226 PASS |

**Third-seed verdict: at s47 the 25% trimmed step-3 package passes
every gated leg as written** — only the second seed (after s23) to
do so, and the first whose parent entered step 3 with a FAIL-form
PV macro (trim47read §A4). Across the three TRIM25P seeds the
package therefore reads **2 of 3 full-package PASS (s23, s47), 1
of 3 failed-solely-on-ES-absolute (s11, pooled by 0.0005)**. The
binding leg keeps moving with seed:

- **ES absolute** is the only leg to fail at 25% anywhere, and only
  at s11 (FAIL both forms there; PASS both at s23 and s47 — s47
  nominally lowest ES pooled of the three TRIM25P seeds, 0.0886).
  At 17% the same leg failed at s23 instead; at the full pool it
  failed at s23. No pool size passes it on all seeds measured.
- **DE gated retention** passes at 25% on all three seeds, but the
  margin thins monotonically in seed order of measurement
  (s11 0.0078 → s47 parent 0.0014 / cumulative 0.0003; s23 parent
  0.0021) — at s47 the cumulative leg's pooled analog fails while
  the gated form passes on all three bootstraps (§A2.1). Q3 loop
  count is 0 at 25% on all three seeds (definition check = 1 on
  the s11 full-pool loop unit); the anomaly item at s47 reads PER
  0.0714, its lowest reading anywhere.
- **PV macro** passes at 25% on all three seeds (s11 −0.0003,
  s23 +0.0061, s47 −0.0022 vs respective parents) — including s47,
  where the parent's own step-2 macro was FAIL-form. In absolute
  pooled-macro levels the s47 candidate (0.2477) is nominally the
  highest of the three TRIM25P seeds (s11 0.2341, s23 0.2452;
  descriptive vs-S11 paired Δ +0.0129 just excludes 0 both
  bootstraps), so the vs-parent pass at s47 is a parity statement
  against an already-elevated parent, not an absolute-level
  improvement claim.
- **PV caps** pass pooled (3/2/2) and per-seed on all three
  TRIM25P seeds — the most stable leg of the package at 25%
  (contrast the full pool: 3 at-bound at s11, 4 FAIL at s23).
- PT §39-form and ç recall pass on all three seeds at every pool
  size measured; neither has ever bound at step 3 in this family.

**Answer to the tasked question:** the third seed *strengthens*
the s23 reading — the 25% trimmed step-3 package is not an
s11-only ES-absolute artefact, and at s47 no leg binds on form
verdicts — but it does **not** license a seed-general "holds at
step 3" claim: the s11 ES-absolute failure stands as written, the
s47 DE cumulative margin (0.0003) is at single-seed
generation-noise scale, and no full-pool s47 comparator exists.
What is MEASURED is: 25% passes fully on 2/3 seeds, fails exactly
one leg on the third; the binding leg is not stable across seeds
or pool sizes; whether any failing/thin leg is a seed property or
a pool-size property remains **INCONCLUSIVE at n=3 seeds** (the
vs-parent legs also move with different parents: TRIM11 / TRIM23 /
TRIM47).

Evidence class: MEASURED paired contrasts per seed (own bootstrap
20,000, seed 20261217; STIT 10,000 agreeing to ≤0.0015 on gated
CI-uppers; DE sensitivity 20,000, seed 20261218). No promotion
follows; §39 nasal-cell block and §49 diagnostic label unchanged.

---

# C. NOT verified / limits

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **Queue states:** label-only reads this pass (§0); PV500-SCORE
  awaited by the single allowed wait-check (540 s ≤ 600 s bound,
  §0); `recognition.complete` markers verified present this pass
  for every native file read (dgx: candidate, parent, TRIM25P-S11;
  dgx2: DEACQ-S47, TRIM25P-S23, PTACQ/PTFS0 sources of the copied
  files). Checkpoint hashes beyond config parentage not re-verified
  (parent sha `cd9bcf1c…` config-read from the candidate config;
  the parent checkpoint file was not re-hashed in this pass). PV
  recognition docs' PARTIAL status is the usual hi/rw/yo-invalid
  form, identical in all arms read. The cross-worker references ran
  on dgx from hash-verified dgx2 copies (§0); no dgx2-native
  recomputation was run.
- **DEACQ-S47 provenance caveat (inherited).** The step-0 anchor's
  E500 queue labels on dgx2 read GEN INCONCLUSIVE / SCORE BLOCKED
  in trim47read §0 despite complete recognition files on disk
  (pooled PER 0.0804 / caps 3 agreement with the coordinator's
  manual figures corroborates file identity there; repeated here
  from the copied file: pooled 0.0804, caps 3 — file-level agreement
  MEASURED, scoring provenance beyond the complete file
  NOT verified). The cumulative DE leg and the descriptive PV
  cumulative contrast inherit this caveat.
- **n=1 seed chain for every s47 statement; n=3 seeds for §B.**
  Cross-seed contrasts (DE vs-S11 +0.0039 ∋ 0, vs-S23 +0.0025 ∋ 0;
  PT vs-S11 −0.0004 ∋ 0, vs-S23 −0.0095 ∋ 0 just; PV macro vs-S11
  +0.0129 excludes 0 just, vs-S23 +0.0011 ∋ 0) are descriptive
  levels, not gates. Form-verdict flips between seeds/pool sizes
  are MEASURED per cell; any seed- or pool-property mechanism
  claim is INCONCLUSIVE/HYPOTHESIS. Every parity statement is
  retention *within the §37/§53 bounds*; equivalence is
  established nowhere. No ES cross-seed paired contrast was run
  (NOT verified beyond the unpaired levels quoted in §B).
- **No STEP3TRIM2-S47 full-pool arm exists** (verified this pass:
  no such tree on either worker), so no single-variable
  compression contrast is estimated at s47 — the 25%-vs-full
  treatment effect at this seed is NOT verified.
- **DE gated legs stand as written.** The mean-utterance form
  passes vs parent (margin 0.0014) and cumulatively (margin
  0.0003 own / 0.0007 sensitivity script); pooled/trimmed/
  winsorized/clipped analogs and leave-one-out rows are labelled
  non-gating sensitivity context per the Neon Q3 companion. The
  pooled analog vs the anchor fails its analog bound
  (+0.0095/+0.0226) — reported, not promoted; the gated form
  passes on all three bootstraps. The anomaly item reads PER
  0.0714 in the candidate with **Neon-Q3 catastrophic-loop count
  0** (also 0 PER>1 / 0 hyp>2×ref units); the definition correctly
  reads 1 for SEQSTEP3TRIM2-S11. No attribution of any DE
  difference to a recipe element is made from this readout.
- **ES legs are different forms, reported separately.** s47:
  paired PASS and absolute PASS both forms. The two forms must
  not be conflated (as at STEP3TRIM2-S23 / TRIM17P-S23).
- **PV macro: vs-parent and absolute reported separately (tasked).**
  Gated form is the vs-parent paired Δ (−0.0022, CI-up +0.0128);
  absolute pooled macros (candidate 0.2477, parent 0.2459, anchor
  0.2403) are a different estimator (corpus-PER language mean) and
  are descriptive levels only. The parent's step-2 FAIL-form
  (trim47read §A4) is inherited context, not re-litigated here:
  the step-3 vs-parent pass does not retroactively change the
  parent's step-2 verdict, and the candidate's absolute macro
  remains nominally above the anchor's in pooled terms.
- **PV caps counting conventions are stated, not conflated.** The
  historical form counts pooled preserve items (both generation
  seeds): candidate 2. The per-seed form counts within each seed
  of 60 valid items: candidate 0@11 + 2@29. Both pass as written
  (margins 1 and 1). Pooled Wilson intervals treat items×seeds as
  independent and are precision summaries only.
- **ç legs:** eval100 recall only (296 tokens: 226 ç + 70 x read
  in the candidate; 224/226 both calibrations); x FA counts at
  n=70 carry no verdict by design (cxreview). EXP-scale FA cells
  were not run on these generations. The deployed
  `identity_calib.py` copy used for apply (worker
  `~/upb/experiments/r9/next/`, sha `4a9628a7…`, verified on dgx
  this pass) matches the local copy used in prior readouts.
- **Caps Type-A** legs reuse triage v2 thresholds verbatim
  (disclosed operators; per-item continuous metrics in the caps
  CSVs). Invalid-language caps (yo) are LOW-quality/INCONCLUSIVE
  everywhere. Both candidate valid PV caps are HIGH quality; all
  candidate DE caps are HIGH. Per-seed PV macro PERs are
  descriptive (no per-seed paired PER inference was tasked or
  run); the pooled-seed PER recomputation validates exactly (max
  diff 0.0).
- **Pool prompt-drops:** per-row drop lists are not exported by
  the trainer. The total `dropped_prompt[2]` = 22 (of 728 pool
  rows) and the per-language effective counts (706; de 121, es
  60) are config-read and match the tasked prediction exactly;
  the per-language drop split is NOT verified beyond those
  effective counts (no per-row record this pass).
- **PT floor** 0.223–0.229 taken from §39's statement; its
  underlying real-speech receipt was not located/re-derived here
  (measured PTACQ11 pooled 0.2255 on the same panel is
  corroboration, not the floor).
- **Bootstraps:** family analyzer own-boot 20,000 reps, seed
  20261217 (sequential over pairs, as in every prior readout of
  this family); STIT cross-check 10,000 reps (paired_recognition
  default); DE gate-sensitivity 20,000 reps, seed 20261218
  (deanomaly conventions). Gated DE/PV forms agree to ≤0.0015
  between the two bootstraps (DE cumulative CI-uppers: own
  +0.0197, STIT +0.0194, sensitivity +0.0193).
- `de_gate_sensitivity.py` / `pv_caps_by_seed.py` (s47 adaptations)
  are new this pass and have no independent second-model review —
  status PROVISIONAL like the rest of this readout. Worker scratch
  `/tmp/trim25ps47read20261219/` on dgx (scripts, mirror, token
  extracts `gen_*.jsonl` / `genpanel_*.jsonl`, output dirs) and
  the local transfer staging `/tmp/trim25ps47xfer/` left in place
  for reproducibility; nothing outside scratch + this dir was
  written. No commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh`
# after `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx `/tmp/trim25ps47read20261219/` (scripts + cx chain
copies from this repo, SHA-256 verified identical to local after
copying: `analyze_trim17pread.py 8d3da8d1…` (verbatim trim25pread
copy), `caps_typea.py 63ccd0a7…`, `contrast_export.py 8c029a0b…`,
`make_panels.py d34fd0b2…`, `de_gate_sensitivity.py 40821959…`
(adapted this pass), `pv_caps_by_seed.py bb398a65…` (adapted this
pass), `spec_s47.json cca3d728…`, `spec_caps.json e0a03797…`;
deployed `identity_calib.py 4a9628a7…` and
`paired_recognition.py d34bebee…` verified on dgx this pass).
Cross-worker copies (§0) hash-verified at all three points (dgx2
source / local staging `/tmp/trim25ps47xfer/` / dgx scratch
mirror). Manifests hashed in place (§0). Single wait-check: one
540 s sleep (≤600 s bound) then one label+file read at 04:04:31Z
found PT500-SCORE + PV500-GEN/SCORE PASS with
`recognition.complete`; no manual scoring, no further polling.

```
# dgx (candidate + native refs via symlinks in nc1mirror; dgx2 refs
#   via hash-verified copies in nc1mirror): paired readout
~/fable-upb-staging/cpu.sh analyze_trim17pread.py spec_s47.json nc1mirror outS47
~/fable-upb-staging/cpu.sh de_gate_sensitivity.py nc1mirror out/de_gate_trim25ps47
~/fable-upb-staging/cpu.sh pv_caps_by_seed.py nc1mirror out/pvseed_trim25ps47
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py out/paired_stit_s47.json \
  t47DE_vs_trim=... t47DE_vs_deacq=... t47DE_vs_s11=... t47DE_vs_s23=... \
  t47ES_vs_trim=... \
  t47PT_vs_ptacq=... t47PT_vs_ptfs0=... t47PT_vs_s11=... t47PT_vs_s23=... \
  t47PV_vs_trim=... t47PV_vs_deacq=... t47PV_vs_s11=... t47PV_vs_s23=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps.json --nc1 nc1mirror --out caps_dgx.csv
# ç DE500 (native wav dir)
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S47DE-EMA/gen_de500/wav genpanel_de500_trim25ps47.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_trim25ps47.jsonl gen_de500_trim25ps47.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_trim25p_s47 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out out/gen_de500_trim25ps47.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  out/apply_de500_trim25ps47_real.json calib_de_cx.json "ç,x" \
  trim25p_s47=/tmp/trim25ps47read20261219/gen_de500_trim25ps47.jsonl --one-vs-rest
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  out/apply_de500_trim25ps47_codec.json calib_codec_de_cx.json "ç,x" \
  trim25p_s47=/tmp/trim25ps47read20261219/gen_de500_trim25ps47.jsonl --one-vs-rest
```

Outputs fetched to `A/` in this dir (mechanical copies; STIT JSON
renamed `paired_stit_A.json`, DE-gate JSON
`de_gate_trim25ps47_s47.json`, PV-seed JSON
`pvseed_trim25ps47_s47.json`). Token-level extracts (`gen_*.jsonl`,
`genpanel_*.jsonl`) remained in worker scratch; reproducible from
the commands above.
