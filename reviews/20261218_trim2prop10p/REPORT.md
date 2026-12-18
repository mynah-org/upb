# STEP3TRIM2 / PROP10P paired readouts — CPU only (2026-12-18)

Two paired readouts in one CPU-only pass. No GPU job queued; no queue entry
created or modified; no manual scoring (every recognition file used here was
produced by a queue entry and read here — §0). All analysis Python ran on the
workers via `~/fable-upb-staging/cpu.sh` after `cd ~/upb && . standalone/env.sh`
(the `$STAGE` alias is unset there; `~/fable-upb-staging` is the deployed
staging root). Worker writes were scratch only
(`/tmp/trim2prop10p20261218/` on dgx and dgx2; left in place for
reproducibility). Scripts copied to scratch were SHA-256-verified identical
to the local copies (§Appendix). Cross-worker baseline copies (dgx→dgx2 for
B parent, dgx2→dgx for A PT references) were hash-verified identical at
source, locally, and at destination (§0). Deliverables in this dir: this
report; scripts `analyze_trim2prop10p.py` (verbatim copy of
`reviews/20261218_covprop/analyze_covprop.py`), `caps_typea.py` (verbatim
copy), `make_panels.py`, `contrast_export.py`, `calib_de_cx.json`,
`calib_codec_de_cx.json` (verbatim copies from `reviews/20261218_trim23l0/`),
`exposure_accounting.py`, `organize_outputs.py`, `de_item_decomp.py`,
`spec_*.json`; full worker summaries `summary_dgx.json` /
`summary_dgx2.json` and full caps files `caps_dgx_full.csv` /
`caps_dgx2_full.csv` at top level; per-arm outputs under
`A/` (SEQSTEP3TRIM2-S11), `B/` (SEQPROP10P-S11): arm-filtered
`unpaired.csv`, `paired_de/es/pt/pv.csv`, `telemetry_rows.csv`, `caps.csv`,
STIT paired JSONs, ç apply JSONs and gen summaries (filtering is mechanical
row selection by `organize_outputs.py`, no recomputation), plus B's
`exposure_accounting.csv` / `exposure_by_language.csv` (also at top level).

**Status: PROVISIONAL.** Both are single-seed (s11) screens on their
preregistered panels (§53–§55; §37-family bounds are the preregistered gate
form for this family, applied to step-3 by analogy as in the s11 step-3
readout). Headline answers, stated up front because both are two-sided:

- **A (fully-trimmed step 3): PV caps cure HOLDS at the ≤3 form (3 valid
  caps vs STEP3TRIM's 6 and TRIM parent's 0) and PV/PT/ES PER carry, but
  the DE retention leg FAILS on the preregistered mean-utterance form**
  (+0.0328 vs TRIM parent, CI-upper +0.102) — driven by a single
  14-phone unit at PER 3.143 (§A2 decomposition; pooled form +0.0045).
  The tasking question ("holds caps ≤3 at step 3 while PER carries?")
  therefore answers YES for PV caps/PV/PT/ES PER and NO for DE
  mean-utterance PER as gated.
- **B (prompt-aware 10%): the DE leg is RESCUED** (CI-upper +0.0080 vs
  parent, was +0.0206 FAIL for as-built PROP10; shrinkage cost vs PROP25R
  now +0.0005 ∋ 0) and ES passes both forms, **but PV still fails**:
  macro CI-upper +0.0258 vs parent (> +0.020) and PV caps valid-only 5
  (> ≤3 form; PROP25R 0). The effective-targeted 10% pool passes DE/ES
  and fails PV — the frontier for as-built selection is now bracketed
  between effective 258 (10%P, PV fail) and 629 rows (25%, PV pass).

## 0. Scoring state, wait-check, cross-copy hashes

Label-only queue reads:

- **SEQPROP10P-S11 (dgx2): all 7 entries PASS** (TRAIN 20:40:09Z …
  PV-SCORE 20:58:23Z, 2026-12-18 UTC), read at 20:59Z.
- **SEQSTEP3TRIM2-S11 (dgx):** at 20:59Z, TRAIN/DE/ES GEN+SCORE and PT-GEN
  PASS, PT-SCORE RUNNING, PV GEN/SCORE PENDING. The single allowed
  wait-check was taken as one sleep of 420 s (≤600 s bound) followed by one
  label-only presence check: at **21:06:14Z** all 9 entries PASS
  (PT-SCORE 20:59:12Z, PV-GEN 21:02:54Z, PV-SCORE 21:05:05Z) and PT/PV
  `recognition.complete` markers present. No manual scoring, no generation
  repeated, no further polling. Entry-level PASS timestamps above were read
  at that check.

Cross-copy hashes (SHA-256, identical at source / local copy / destination):
dgx→dgx2 DEACQ DE `139f76f9…`, PV `7abe6287…`, DEACQ config `f286a2cd…`,
SEQDEREPLAY config `e9bad049…` (exposure validation only); dgx2→dgx PTACQ
`3e1182ff…`, PTFS0 `dfa59ad0…` (each matching the values on record in
covprop/trimprop). Mirror roots (`/tmp/trim2prop10p20261218/nc1mirror/`)
hold symlinks to the deployed tree for native arms and the verified copies
above, so B numbers are bit-identical to running them on dgx and vice versa.

Manifests hashed **in place** this pass: trimmed PT donor
`staging-trim4/pt_dose/R1.jsonl` `42e17ef4…`, trimmed dees replay
`staging-trim3/replay_dees_trim.jsonl` `b745ae4e…` (dgx); PROP10P pool
`staging-prop10p/replay_prop10p.jsonl` `81a971ca…`, PROP25 pool
`staging-prop25/replay_prop25.jsonl` `49b52473…`, PROP10 pool
`staging-prop10/replay_prop10.jsonl` `85d082d8…`, full source
`exp/s1/seqrep_replay/replay_mixed.jsonl` `ebbbd45f…` (dgx2) — each
identical to the corresponding arm config's `manifests_sha256` (§A1/§B1).

---

# A. SEQSTEP3TRIM2-S11 — step-3, trimmed replay AND trimmed PT donor (dgx, §55)

Arm: third cumulative step DE→ES→PT from the trimmed step-2 parent
SEQTRIM-S11 (parent sha `42ca04f8…`), λ_vel=1.0 recipe, replay = trimmed
DE+ES+PV manifest, PT donor **trimmed** (the §55 change vs SEQSTEP3TRIM,
whose PT donor was untrimmed). Contrasts: retention vs step-2 parent
SEQTRIM-S11; cumulative anti-ratchet anchor DEACQ-S11 (step-0) for DE per
§53; PT vs §39 floor/FS0, vs SEQSTEP3TRIM (untrimmed-donor version) and vs
SEQSTEP3-S11 λ1 (untrimmed step-3); PV vs SEQTRIM parent. The
STEP3TRIM2-vs-STEP3TRIM contrast is single-variable (donor manifest only,
§A1) — the clean test of the trimmed PT donor at step 3.

## A1. Config verify (from `SEQSTEP3TRIM2-S11/train/config.json`, this run)

| field | STEP3TRIM2 actual | STEP3TRIM (untrimmed donor) reference | expected (tasking §55) |
|---|---|---|---|
| parent | `SEQTRIM-S11/train/checkpoint_000500.pt`, EMA, sha **`42ca04f8…`** (config-read; full `42ca04f8e6ae…`) | identical | `42ca04f8…` ✓ |
| `replay_rows` / by language | **2824**: cs340 **de484** en327 **es241** hi284 it373 sw360 xh70 yo345 | identical counts | trimmed de/es effective rows present ✓ |
| replay manifest | `staging-trim3/replay_dees_trim.jsonl` sha **`b745ae4e…`** (hashed in place) | identical file | trimmed dees ✓ |
| `donor_rows` / language | **194** / pt | 194 / pt | ✓ |
| donor manifest | `staging-trim4/pt_dose/R1.jsonl` sha **`42e17ef4…`** (hashed in place) | `exp/s1/pt_dose/R1.jsonl` sha `e86516cf…` (untrimmed) | trimmed PT donor ✓ — the only config difference vs STEP3TRIM besides donor seconds |
| `donor_seconds` | **2820.604** | 2900.86 | trimmed donor removes 80.3 s over the same 194 rows |
| λ_vel / null / eos / z | 1.0 / 0.0 / 0.01 / 0.0 | identical | ✓ |
| share / seed / steps | 0.25 / 11 / 500 | identical | ✓ |
| `dropped_prompt` | [2, 0, 1, 0] | identical vector | ✓ |

So STEP3TRIM2 vs STEP3TRIM differs **only** in the PT donor manifest
(trimmed `42e17ef4…`, 2820.6 s vs untrimmed `e86516cf…`, 2900.9 s; same
194 rows, same untrimmed dev manifest `ddd1a390…` in both configs). Parent,
replay, counts and recipe are identical — §A3/§A4's STEP3TRIM contrasts are
the donor-trimming treatment effect at step 3 (single s11 chain).
Telemetry (context, MEASURED): late (step ≥50) median
`anchor_vel_weighted_ratio` 0.00799 (STEP3TRIM2) vs 0.00781 (TRIM parent,
covprop §C1) — same aggregate anchor dose class.

## A2. Paired retention vs step-2 parent + cumulative anchor (§53 anti-ratchet)

| panel | contrast | STEP3TRIM2 mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (own boot, 20000) | STIT CI | caps S3T2/base |
|---|---|---|---|---|---|---|
| DE500 | vs SEQTRIM (step-2 parent) | 0.1185 (0.0865) | 0.0857 (0.0820) | **+0.0328 [−0.0073, +0.1020]** | +0.0328 [−0.0070, +0.1021] | 7 / 5 |
| DE500 | vs DEACQ-S11 (step-0 anchor) | 0.1185 (0.0865) | 0.0835 (0.0790) | **+0.0349 [−0.0019, +0.0997]** | +0.0349 [−0.0015, +0.0989] | 7 / 3 |
| ES500 | vs SEQTRIM (step-2 parent) | 0.0938 (0.0908) | 0.0974 (0.0940) | **−0.0036 [−0.0119, +0.0041]** | −0.0036 [−0.0119, +0.0042] | 0 / 0 |

Units 100, coverage 1.000 throughout. Reading (MEASURED):

- **ES retention vs parent: PASS** under the §37-family analog bound
  (point ≤ +0.015, CI-upper ≤ +0.020): point −0.0036, CI-upper +0.0041.
  Absolute ES pooled 0.0908 / mean-utt 0.0938 is also inside the 0.095
  step-2 acquisition value on both forms (retention readout, stated for
  completeness; §C2 note form).
- **DE retention vs parent: FAIL on the preregistered mean-utterance
  paired form** — point +0.0328 exceeds +0.015, CI-upper +0.1020 exceeds
  +0.020 (STIT agrees to 4 dp). The cumulative step-0 anchor contrast
  fails identically (+0.0349, CI-up +0.0997). **But the decomposition is
  load-bearing and is reported with the failed verdict, not instead of
  it** (`de_item_decomp.py`, MEASURED on the recognition files):
  - One unit, `de__5283_4428_000564` (ref_len 14 phones), has PER
    **3.143** (44 edits) in STEP3TRIM2 vs 0.071 (TRIM), 0.214 (parent),
    0.071 (STEP3TRIM) — not frame-capped in any arm. It contributes
    +3.071/100 = **+0.0307 of the +0.0328 mean Δ** vs TRIM.
  - Without that single unit the mean Δ vs TRIM is **+0.0021** and vs
    parent **+0.0057** (leave-one-out sensitivity, computed here, NOT a
    gate form); the CI excludes 0 on neither sign once it is removed in
    point terms (W/T/B vs TRIM with it: 45/10/45, STIT sign p = 1.0).
  - On the **pooled** form the same contrasts are +0.0045 (vs TRIM:
    1031/11918 vs 977/11918 edits) and +0.0076 (vs parent) — inside the
    analog bounds.
  - The next-largest deteriorations are +0.447 (one 38-phone unit, PER
    0.684 vs 0.237) and +0.174/+0.164; 45 units improve vs 45 worsen.
  Reading: the DE leg failure is a **single-short-unit catastrophic
  generation** on this seed/panel, not a broad retention loss — but the
  gate as written (mean-utterance, the form every prior readout in this
  family used for DE) fails, both bootstraps agree, and no post-hoc
  redefinition is applied here. §A6 carries both statements. DE caps
  7/100 vs TRIM 5 are real item-level costs inside the pooled number
  (§A5; all 7 v2 Type-A HIGH, PERs 0.058–0.101 — the catastrophic unit
  above is *not* a cap).
- **No broad ratchet claim is made either way for DE:** cumulative vs
  step-0 is +0.0349 on the gated form (same single unit) / +0.0076 pooled.
  For STEP3TRIM (covprop §C2) the same contrasts were −0.0017 vs TRIM and
  +0.0004 vs DEACQ — the trimmed-donor change coincides with this one
  unit's blowup on this chain; with n=1 unit the attribution of that unit
  to donor trimming vs seed stochasticity is INCONCLUSIVE (no second
  seed, no per-unit replication).

## A3. PT acquisition (vs floor/FS0, vs direct, vs STEP3TRIM, vs untrimmed λ1 step-3)

STEP3TRIM2 PT500: pooled PER **0.2354**, mean-utterance **0.2355**, caps
**0/100**, valid, COMPLETE. References measured here on hash-verified
copies / native dgx files: SEQSTEP3TRIM-S11 (untrimmed donor) pooled
0.2253 / mean-utt 0.2267, caps 4; SEQSTEP3-S11 λ1 pooled 0.2410 /
mean-utt 0.2405, caps 3; PTACQ-S11 direct pooled 0.2255 / mean-utt 0.2268,
caps 1; PTFS0-S11 control pooled 0.3654 / mean-utt 0.3640, caps 3;
real-speech floor **0.223–0.229** from §39's statement (underlying receipt
not re-derived here — NOT verified beyond §39; PTACQ's measured 0.2255 on
the same panel is corroboration, not the floor itself).

| contrast (paired, 100/100, coverage 1.000) | Δ mean PER 95% CI (own) | STIT CI | caps S3T2/ref |
|---|---|---|---|
| vs SEQSTEP3TRIM (untrimmed donor, single-variable) | **+0.0088 [−0.0040, +0.0230]** | +0.0088 [−0.0040, +0.0226] | **0 / 4** |
| vs SEQSTEP3-S11 λ1 (untrimmed step-3) | **−0.0050 [−0.0174, +0.0068]** | −0.0050 [−0.0178, +0.0070] | 0 / 3 |
| vs PTACQ11 direct reference | **+0.0086 [−0.0065, +0.0243]** | +0.0086 [−0.0067, +0.0246] | 0 / 1 |
| vs PTFS0 control | **−0.1285 [−0.1489, −0.1084]** | −0.1285 [−0.1486, −0.1081] | 0 / 3 |

Reading (MEASURED):

- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  0.2355 ≤ 0.223+0.05 = 0.273 (margin 0.038 on mean-utt; pooled margin
  0.038 as well). Paired vs FS0 CI entirely below 0 (−0.1285) ✓.
- **Donor trimming costs no measurable PT PER:** the single-variable
  contrast vs STEP3TRIM is +0.0088 with CI ∋ 0 (benefit/harm of trimming
  bounded by [−0.0040, +0.0230] — not equivalence, and the point is
  nominally worse). Vs PTACQ direct, +0.0086 ∋ 0; vs the untrimmed λ1
  step-3 lineage, −0.0050 ∋ 0. So PT acquisition to direct level is
  retained in point terms on every contrast, at a nominal +0.009 vs both
  STEP3TRIM and PTACQ.
- **Caps: PT caps 0/100 vs STEP3TRIM's 4/100** (STIT: 0 better / 4 worse
  sentences for the reference, sign p = 0.125 — item-count level, all 4
  reference caps Type-A in covprop §C5). Trimming the donor removes the
  step-3 PT cap debit on this chain; no PER cost is resolved at n=100.

## A4. PV panel vs step-2 parent, vs STEP3TRIM, vs λ1 step-3 (macro + caps)

| contrast | macro Δ (own stratified) | STIT pooled-valid | caps valid S3T2/base | caps all S3T2/base |
|---|---|---|---|---|
| vs SEQTRIM-S11 (step-2 parent, valid 0) | **−0.0001**, CI-up **+0.0099** [−0.0100, +0.0099] | −0.0001 [−0.0101, +0.0103] | **3 / 0** | 12 / 5 |
| vs SEQSTEP3TRIM (valid 6) | −0.0030, CI-up +0.0085 [−0.0144, +0.0085] | −0.0030 [−0.0147, +0.0087] | **3 / 6** | 12 / 15 |
| vs SEQSTEP3-S11 λ1 (valid 12) | −0.0093, CI-up +0.0022 [−0.0204, +0.0022] | −0.0093 [−0.0210, +0.0026] | **3 / 12** | 12 / 24 |

Per-language valid Δ vs TRIM (12 units, straddle 0): cs +0.0037,
en +0.0057, it +0.0043, sw −0.0176, xh +0.0035. Vs STEP3TRIM:
cs +0.0046, en +0.0018, it +0.0053, sw −0.0209, xh −0.0060.
Reading (MEASURED):

- **PV macro PER: PASS-analog on all three contrasts** (CI-uppers
  +0.0099 / +0.0085 / +0.0022 ≤ +0.020), with the widest margin of the
  step-3 lineages on this panel. Vs the parent the macro is at parity
  (−0.0001, CI straddles 0 — within bounds, not equivalence).
- **Caps: the ≤3 form now HOLDS at step 3.** Valid caps **3** — exactly
  at the gate bound (+3 items vs the TRIM parent's 0), vs STEP3TRIM's 6
  (halved again: 12 → 6 → 3 across λ1-untrimmed → trimmed-replay →
  fully-trimmed), vs λ1 step-3's 12 (quarter). All 3 valid caps are v2
  Type-A (`A_silent`: en 2 HIGH trails 9.7/14.2 s, xh 1 MEDIUM-quality
  PER 0.400 trail 15.5 s — §A5). So donor trimming halves the remaining
  step-3 PV cap count relative to STEP3TRIM on this chain (3 vs 6,
  item-count level, STIT sentence-wise 1 worse / 4 better p = 0.375):
  the direction the §55 hypothesis predicted, at single-seed resolution.

## A5. ç recall on DE500 wavs + Type-A caps

Same chain as covprop §A5 (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` (coverage 296/296: 226 ç + 70 x) →
`identity_calib.py apply --one-vs-rest`, both calibrations). Recall only is
gated at n=226 ç (x FA at n=70 reported as counts, no verdict, per cxreview):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **STEP3TRIM2** | real −3.8497 | **225/226** | **0.9956 PASS** | 1/70 |
| **STEP3TRIM2** | codec −3.7168 | **225/226** | **0.9956 PASS** | 0/70 |
| STEP3TRIM (reference, covprop §C5) | real / codec | 226/226, 226/226 | 1.0000 | 2/70, 0/70 |

**ç recall PASS (≥0.95) under both rules**, one token under the full
denominator — the acquired ich-Laut survives three steps including the
trimmed PT donor. (The §A2 catastrophic unit is a 14-phone item; its ç
tokens, if any, are inside the 225/226 selected-token count — the recall
leg is a selected-token measurement, not a per-unit guarantee.)

Type-A (`A/caps.csv`, v2 rule): STEP3TRIM2 valid caps all Type-A v2 —
DE 7/7 `A_silent` HIGH (trails 7.0–10.5 s, PERs 0.058–0.101; v1 split
5 A / 2 B `text_never_complete`, rescued by the v2 tail rule exactly as
in prior readouts); PT 0 caps; PV valid 3/3 `A_silent` (2 HIGH + 1
MEDIUM-quality xh PER 0.400); invalid-language PV caps (yo 9) LOW
INCONCLUSIVE. References re-classified here: STEP3TRIM PV valid caps
6/6 v2 Type-A HIGH, SEQSTEP3-S11 λ1 PV valid caps 12/12 v2 Type-A HIGH —
trimming changes the *count*, not the cap *type* (silent-after-completion
EOS-margin failures throughout).

## A6. Verdict — does fully-trimmed donor+replay hold caps ≤3 at step 3 while PER carries?

| §49/§37-analog quantity | result | bound | verdict |
|---|---|---|---|
| DE retention vs SEQTRIM parent (gated mean-utt form) | +0.0328, CI-up +0.1020 | point ≤+0.015, CI-up ≤+0.020 | **FAIL** (single-unit driven, §A2; pooled +0.0045) |
| DE cumulative vs DEACQ anchor (gated form) | +0.0349, CI-up +0.0997 | same analog | **FAIL** (same unit; pooled +0.0076) |
| ES retention vs SEQTRIM parent | −0.0036, CI-up +0.0041 | same analog | **PASS** |
| PT acquisition | 0.2355 mean-utt; within 0.05 of floor ✓; vs FS0 −0.1285 CI<0 ✓; vs PTACQ +0.0086 ∋0; vs STEP3TRIM +0.0088 ∋0 | §39 gate form | **PASS** (caps 0 vs 4) |
| PV macro vs SEQTRIM / vs STEP3TRIM | CI-up +0.0099 / +0.0085 | CI-up ≤ +0.020 | **PASS / PASS** |
| PV caps valid-only | **3** (TRIM 0; STEP3TRIM 6; λ1 step-3 12) | ≤3 | **PASS-form (at bound)** |
| ç recall (DE500) | 225/226 both rules | ≥0.95 | **PASS** |

**Answer: caps yes, PER carries except the DE gated leg.** Fully trimming
the PT donor on top of the trimmed replay holds step-3 PV caps at the ≤3
bound (3, vs 6 for STEP3TRIM and 12 for the untrimmed λ1 step-3), keeps
PV macro PER at parent parity on every contrast, acquires PT to direct
level with 0 caps (vs STEP3TRIM's 4) at no resolvable PER cost
(+0.0088 ∋ 0, single-variable), and retains ES. The one failing leg is
DE on the preregistered mean-utterance form, and it is one 14-phone unit
(PER 3.143, not capped) contributing 94% of the mean Δ; pooled DE Δ is
+0.0045 vs parent-substitute TRIM. Evidence class: MEASURED on this
single s11 chain. Scope: (i) the DE unit's attribution to donor trimming
vs stochastic generation is INCONCLUSIVE at n=1 unit / 1 seed — the gate
verdict FAIL stands regardless, and a second seed is the discriminating
measurement, not a redefinition of the form; (ii) PV caps 3 sits exactly
at the bound (TRIM parent is 0, so vs parent it is +3 items); (iii)
retention CIs straddle 0 wherever parity is claimed — within-bounds, not
equivalence; (iv) §39 nasal-cell block and §49 diagnostic label unchanged
— no promotion follows from this readout.

---

# B. SEQPROP10P-S11 — prompt-aware 10% pool, effective 258 (dgx2, §55)

Arm: exact SEQQDEREPLAY λ=1 recipe (parent DEACQ-S11@500 EMA, ES donor
share 0.25, 500 steps, seed 11) with the prompt-aware 10% pool
(`reviews/20261218_prop10p/`: prefix-extended sha-order selection
targeting *effective* counts, simulation-validated). Contrasts per
tasking: DE Δ vs parent (the PROP10 failure point was CI-upper +0.0206)
and vs PROP25R (shrinkage cost 25%→10% prompt-aware); ES both forms; PV
macro/caps; ç recall; exposure accounting (§B6, owner ask).

## B1. Config verify (from `SEQPROP10P-S11/train/config.json`, this run)

| field | PROP10P actual | PROP10 (as-built) reference | predicted (prop10p §3) |
|---|---|---|---|
| pool file `staging-prop10p/replay_prop10p.jsonl` sha `81a971ca…` (hashed in place) | **284 lines**: cs34 **de66** en33 hi28 **it45** sw36 xh7 yo35 | 258 lines (de48, it37) | 284 pool rows ✓ |
| `replay_rows` (trainer-effective) | **258** | 227 | **258 ✓ exact** |
| `replay_rows_by_language` | cs34, **de48**, en33, hi28, **it37**, sw36, xh7, yo35 | de26, it28 (rest identical) | de48 / it37 restored ✓ |
| `dropped_prompt` | [0, 0, **26**, 0] | [0, 0, 31, 0] | **26 ✓ exact** (de −18, it −8 of the extended pool) |
| λ / eos / z / share / seed / steps | 1.0 / 0.01 / 0.0 / 0.25 / 11 / 500 | identical | ✓ |
| parent / donor | DEACQ-S11 EMA `540bfcdb…` / es R1 241 rows `849d1c47…` | identical | ✓ |

So the trainer-config effective counts match the simulation prediction
**exactly** (258 effective, de 48, `dropped_prompt[2]` = 26): the
prompt-aware builder's validated model (§2 of prop10p) is confirmed by a
trainer run. The trained de dose is now the designed 48 rows (was 26 =
5.4% of source), and the pool is a strict superset of PROP10's 258 rows.
Telemetry (context, MEASURED): late median `anchor_vel_weighted_ratio`
0.0142 (PROP10P) vs 0.0106 (PROP25R) and 0.0144 (PROP10) — same λ,
higher realised ratio on the smaller pool, unchanged by prompt-awareness.

## B2. DE retention (primary) + shrinkage cost 25%→10% prompt-aware

| contrast | PROP10P pooled/mean-utt | baseline pooled/mean-utt | paired Δ 95% CI (own) | STIT CI | caps PROP10P/base |
|---|---|---|---|---|---|
| vs parent DEACQ-S11 | 0.0825 / 0.0856 | 0.0790 / 0.0835 | **+0.0020 [−0.0042, +0.0080]** | +0.0020 [−0.0041, +0.0081] | 6 / 3 |
| vs PROP25R (629 eff. rows) | 0.0825 / 0.0856 | 0.0824 / 0.0851 | **+0.0005 [−0.0054, +0.0063]** | +0.0005 [−0.0056, +0.0065] | 6 / 4 |

Units 100, coverage 1.000; W/T/B vs parent 37/15/48, vs PROP25R 43/18/39.
Reading (MEASURED):

- **Primary endpoint now PASSES:** point +0.0020, **CI-upper +0.0080 ≤
  +0.020 with margin 0.0120** (both bootstraps agree) — the exact leg
  as-built PROP10 failed at +0.0206. Prompt-awareness (de effective
  26→48, pool 227→258) removes the measured DE degradation; the CI now
  straddles 0 (parity within noise, not equivalence).
- **Shrinkage cost 25%→10%P is no longer measurable on DE:**
  PROP10P−PROP25R = +0.0005 [−0.0054, +0.0063] ∋ 0, vs PROP10−PROP25R
  +0.0092 CI>0 (covprop §B2). Any prompt-aware shrinkage cost on DE is
  bounded ≤0.0063 PER at n=100 (a small-difference statement, not
  equivalence). DE caps 6 vs PROP25R 4 / parent 3 — item-count debit,
  all v2 Type-A HIGH (§B4).

## B3. ES + PV

ES: PROP10P pooled **0.0823** / mean-utt 0.0852, caps 0 — **both forms
≤0.095 PASS** (margins 0.0127 / 0.0098), the widest ES margins of the
PROP family. Paired PROP10P−PROP25R **−0.0089 [−0.0188, −0.0000]**
(STIT hi −0.00008; own-bootstrap hi −0.00003 by the printed precision —
the interval just touches 0; no superiority claim either form, and ES
is the donor language, insensitive to replay size in this range).

PV vs parent: macro **+0.0129, CI-upper +0.0258 FAIL** (exceeds +0.020
by 0.0058; CI [−0.0007, +0.0258] straddles 0 at the low end but breaches
at the top; STIT pooled-valid +0.0129 [−0.0006, +0.0259] agrees;
STIT sign p = 0.018 — a real mean tendency). Per-language valid Δ vs
parent all nominally positive: cs +0.0065, en +0.0050, it +0.0159,
sw +0.0177, xh +0.0193 (12 units each, all CIs straddle 0 individually).
PV vs PROP25R: macro **+0.0060, CI-upper +0.0185** (≤ +0.020-form PASS
on this contrast; STIT +0.0186 agrees), CI ∋ 0. Caps valid-only **5**
(en 2, sw 1, xh 2) vs parent 1, PROP25R 0 — **exceeds the ≤3 form by
2**; all-lang 16 (yo 10, hi 1 invalid). All 5 valid caps v2 Type-A
(3 HIGH + 2 MEDIUM-quality, §B4); STIT sentence-wise vs PROP25R 5 worse / 0
better (p = 0.0625 — item-count level).
Reading (MEASURED): prompt-awareness rescues DE but **not PV**. Against
the parent (the §53 endpoint form) the PV macro CI-upper breaches by
0.0058 and caps exceed the bound by 2 items; against PROP25R the
shrinkage is within the +0.020 form on PER (CI-up +0.0185) while caps
still regress 5 vs 0. PROP10 (as-built) failed PV vs parent by more
(+0.0277 CI-up, caps 4): prompt-awareness improves the PV point
(+0.0159 → +0.0129) and the CI-upper (+0.0277 → +0.0258) without
crossing either bound, and caps nominally worsen (4 → 5, one item).

## B4. ç recall (DE500 wavs) + Type-A caps

Same chain as §A5 (296/296 tokens read; 100/100 join):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **PROP10P** | real | **225/226** | **0.9956 PASS** | 2/70 |
| **PROP10P** | codec | **225/226** | **0.9956 PASS** | 1/70 |
| PROP10 (reference, covprop §B4) | real / codec | 225/226, 225/226 | 0.9956 | 6/70, 3/70 |

**ç recall PASS (≥0.95) under both rules** — identical selected-token
recall to as-built PROP10 and one token under the full denominator. The
acquired ich-Laut survives the prompt-aware 10% pool; the failing legs
are general PV PER/caps, not the contrast.

Type-A (`B/caps.csv`, v2 rule): PROP10P DE caps **6/6 valid Type A HIGH**
(`A_silent`, trails 5.8–10.5 s); PV valid caps 5/5 Type A (3 HIGH +
2 MEDIUM-quality xh/sw items PER 0.40–0.44, trails 15.0–16.6 s);
invalid-language PV caps (yo 10, hi 1) LOW INCONCLUSIVE. PROP25R ref
DE 4/4 v2 Type-A HIGH. Cap *type* is unchanged — silent-after-completion
EOS-margin failures; the PV failure legs are the count (5 vs 0) and the
macro CI-upper, not a new failure mode.

## B5. Branch verdict — minimum-replay frontier (effective counts)

| tasking criterion | result | bound | verdict |
|---|---|---|---|
| DE CI-upper vs parent | +0.0080 (own) / +0.0081 (STIT); point +0.0020 | ≤ +0.020 | **PASS (margin 0.012)** |
| DE shrinkage vs PROP25R | +0.0005 [−0.0054, +0.0063] ∋ 0 | 0-form | no measurable cost (bounded ≤0.0063) |
| ES PER | pooled 0.0823 / mean-utt 0.0852 | ≤ 0.095 | **PASS (both forms)** |
| PV macro CI-upper vs parent | +0.0258 (STIT +0.0259) | ≤ +0.020 | **FAIL by 0.0058** |
| (PV macro vs PROP25R) | +0.0185 (STIT +0.0186) | ≤ +0.020-form | PASS-form |
| PV caps valid-only | 5 (PROP25R 0, parent 1) | ≤3-form | **FAIL by 2** |
| ç recall | 225/226 both rules | ≥0.95 (context) | **PASS** |

**Branch: PARTIAL — 10% effective-targeted passes DE/ES, fails PV.**
The prompt-drop artefact is removed as a confound (config = simulation
exactly, §B1) and with it the DE failure: the as-built PROP10 failure
was therefore substantially the *effective-dose* shortfall (de 26 rows,
227 total), not pool shrinkage per se. What remains is a PV-only
frontier: at 258 effective rows PV macro CI-upper vs parent breaches
(+0.0258) and caps are 5, while at 629 effective rows (PROP25R) both
pass-form (macro CI-up +0.0171 vs parent in trimprop §B3, caps 0). The
minimum-replay frontier on the PV leg therefore lies in **(258, 629]
effective rows** for this recipe/seed/panel; on the DE leg the
prompt-aware 10% already passes with margin and the shrinkage cost vs
25% is unmeasurable (≤0.0063 bounded).

**Next probe justified?** A further *downward* probe (5%) is NOT
justified: every failing leg is PV, PV already fails at 10%P, and
shrinking further only raises repetitions/row (§B6: 11.6× at 258 rows)
while removing unique contexts. If the frontier must be refined, the
discriminating arm is a **prompt-aware ~15–17% pool** (~390–440
effective rows, de ~72–82): it sits inside the bracketed PV frontier
interval, tests whether PV passes at an intermediate effective dose,
and keeps the de dose at design by construction. That is a coordinator
decision, not a recommendation to queue from this readout: the margins
are single-seed (PV-vs-parent breach 0.0058 with CI straddling 0 at its
low end; caps 5 vs 0 is 5 items), and PROP25R (629 effective) remains
the smallest *proven* pool. Evidence class: MEASURED paired contrasts;
frontier statement is the conjunction of the PROP10P (this readout),
PROP10 (covprop §B) and PROP25R (trimprop §B) measured points.

## B6. Exposure accounting (owner ask: effective seconds + repetitions/row)

Computed by `exposure_accounting.py` (§Appendix) from configs+manifests
on dgx2: dedup by filename, then the validated prompt-assignment
simulation (seed 13; self-prompt exemption) — simulated effective counts
match every arm's trainer `config.json` `replay_rows` **exactly**
(258 / 629 / 227 / 2583), which also validates the simulation a fourth
time (FULL). Draws = steps × replay_rows_per_step from each config
(500 × 6 = 3000 everywhere). Mean repetitions/row = draws / effective
rows (expectation under uniform sampling from the effective pool);
expected presented seconds = repetitions × effective seconds
(= draws × mean row duration). Full tables:
`exposure_accounting.csv`, `exposure_by_language.csv`, `exposure.json`.

| pool | pool rows (raw → deduped) | effective rows | dropped_prompt | effective seconds (unique) | mean row dur. | draws | mean reps/row | expected presented s |
|---|---|---|---|---|---|---|---|---|
| FULL (SEQDEREPLAY λ1) | 2824 → 2584 | **2583** | 1 | **21832.7** | 8.45 s | 3000 | **1.16×** | 25357 |
| PROP25R (25%) | 647 → 647 | **629** | 18 | **5146.5** | 8.18 s | 3000 | **4.77×** | 24546 |
| PROP10P (10% targeted) | 284 → 284 | **258** | 26 | **2145.9** | 8.32 s | 3000 | **11.63×** | 24953 |
| PROP10 (10% as-built, context) | 258 → 258 | 227 | 31 | 1738.4 | 7.66 s | 3000 | 13.22× | 22975 |

Reading (MEASURED arithmetic on measured counts; sampling-uniformity is
the stated expectation assumption):

- **Unique exposure scales with the pool; presented exposure does not.**
  Draws are matched (3000), so expected presented replay audio is
  ~23–25.4k s at every pool size (mean durations 7.7–8.5 s/row) — the
  pools differ in *unique* seconds (21832.7 → 5146.5 → 2145.9 s) and
  therefore in repetitions/row (1.16× → 4.77× → 11.63×), not in total
  audio heard. Shrinking the pool trades unique contexts for repetition
  at fixed presented dose — exactly the §54 diminishing-information
  argument, now quantified per arm.
- **Prompt-awareness buys dose, not repetition relief:** PROP10P vs
  PROP10 raises unique effective seconds 1738.4 → 2145.9 (+23%) and
  *lowers* repetitions/row 13.22× → 11.63× (more unique rows share the
  same 3000 draws), restoring the designed de dose (de unique seconds
  368.7 → 683.2 s; de speakers 12 → 20, prop10p diagnostics). That dose
  restoration is the measured difference between the PROP10 DE failure
  and the PROP10P DE pass (§B2); it does not rescue PV (§B3), whose
  binding constraint on this chain is unique-context count (258 rows,
  2145.9 unique s) rather than de dose specifically — PV languages each
  contribute only their proportional slice (per-language table in
  `exposure_by_language.csv`; e.g. xh 7 rows / 42.6 s at 10%P vs 18 rows
  / 117.8 s at 25%).
- Per-language repetitions/row are uniform in expectation (same
  3000/effective-rows for every row under uniform sampling); the
  per-language *presented* seconds are repetitions × per-language
  effective seconds (in `exposure_by_language.csv` via the pool totals).
  Actual per-row draw counts were not exported by the trainer
  (NOT-verified, §C) — 3000/N is the expectation, stated as such.

---

# C. NOT verified / limits (both readouts)

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **Queue states:** initial label reads (§0) plus the single wait-check;
  `recognition.complete` markers verified present for every recognition
  file read (missing = [] in both summaries). Checkpoint hashes beyond
  config parentage not re-verified (parent shas read from each arm's
  config: STEP3TRIM2/TRIM-parent `42ca04f8…`, PROP10P/PROP25R/PROP10
  parent `540bfcdb…`).
- **Single s11 chains.** Every parity statement is retention *within the
  §37/§53 bounds*; CIs straddle 0 wherever parity is claimed and
  equivalence is established nowhere. §37-family s23 confirmations remain
  owed before any promotion use.
- **A-DE gated leg:** the DE FAIL is on the preregistered mean-utterance
  form and stands as written; the single-unit decomposition (+ pooled
  form) is sensitivity context, not a gate redefinition. Attribution of
  that unit to donor trimming is INCONCLUSIVE (n=1 unit, 1 seed).
- **A caps:** PV valid caps 3 sits exactly at the ≤3 bound — one item
  of generation noise either way flips the form verdict; the 12→6→3
  ladder is item-count evidence on one seed.
- **ç legs:** eval100 recall only (296 tokens: 226 ç read = selected in
  both candidate arms; recall 225/226 under both calibrations in both
  arms); x FA counts at n=70 carry no verdict by design (cxreview).
  EXP-scale FA cells were not run on these generations. The deployed
  `identity_calib.py` copies used for apply (worker
  `~/upb/experiments/r9/next/`, sha `4a9628a7…` on both workers, verified
  this pass) match the local copy used in prior readouts.
- **Caps Type-A** legs reuse triage v2 thresholds verbatim (disclosed
  operators; per-item continuous metrics in the caps CSVs);
  invalid-language caps (yo/hi/rw) are LOW-quality/INCONCLUSIVE
  everywhere. One A PV valid cap (xh, PER 0.400) and two B PV valid caps
  (xh PER 0.400, sw PER 0.444) are MEDIUM-quality — counted in the
  ≤3-form totals, not in HIGH evidence.
- **Pool prompt-drops:** per-row drop lists are not exported by the
  trainer; per-language attribution is config effective counts minus
  in-place-counted pool-file counts (B) / config-read (A), and the
  exposure simulation (§B6) reproduces all four configs' effective
  counts exactly. Actual per-row draw counts are NOT-verified —
  repetitions/row are expectations under uniform sampling.
- **PT floor** 0.223–0.229 taken from §39's statement; its underlying
  real-speech receipt was not located/re-derived here (measured PTACQ11
  pooled 0.2255 on the same panel is corroboration, not the floor).
- Worker scratch `/tmp/trim2prop10p20261218/` on dgx/dgx2 (scripts,
  mirror copies, token extracts `gen_*.jsonl`) left in place for
  reproducibility; nothing outside scratch + this dir was written. No
  commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx/dgx2 `/tmp/trim2prop10p20261218/` (scripts + cx chain copies
from this repo, SHA-256 verified identical to local: `analyze_trim2prop10p.py
8d3da8d1…`, `caps_typea.py 63ccd0a7…`, `make_panels.py d34fd0b2…`,
`contrast_export.py 8c029a0b…`, `calib_codec_de_cx.json ee3ab2b5…`,
`calib_de_cx.json 4c1b232e…`, `spec_dgx.json 1d61ef94…`,
`spec_dgx2.json 43bdf703…`, `exposure_accounting.py 0a8ba0b6…`; deployed
`identity_calib.py 4a9628a7…` and `paired_recognition.py d34bebee…`
identical on both workers, verified this pass). Cross-worker copies (§0)
hash-verified at all three points (source / local staging / destination).
Manifests hashed in place (§0). One wait: sleep 420 s (≤600 s bound) +
single label-only check at 21:06:14Z; no manual scoring. Outputs were
fetched and split per arm locally by `organize_outputs.py` (row filters
only). A-DE item decomposition: `de_item_decomp.py` (local copy here,
run on dgx via cpu.sh, output in §A2).

```
# dgx2 (B): paired readout + exposure + STIT cross-check + caps Type-A + ç DE500
~/fable-upb-staging/cpu.sh analyze_trim2prop10p.py spec_dgx2.json nc1mirror outB
~/fable-upb-staging/cpu.sh exposure_accounting.py exposure_out nc1mirror
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py outB/paired_stit_B.json \
  p10pDE_vs_parent=... p10pDE_vs_prop25r=... p10pES_vs_prop25r=... \
  p10pPV_vs_parent=... p10pPV_vs_prop25r=...
PYTHONPATH=... ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx2 --spec spec_caps_dgx2.json --nc1 nc1mirror --out caps_dgx2.csv
# ç DE500 for PROP10P (make_panels gen → contrast_export → identity_calib apply ×2 rules)

# dgx (A): paired readout + STIT cross-check + caps Type-A + DE decomposition + ç DE500
~/fable-upb-staging/cpu.sh analyze_trim2prop10p.py spec_dgx.json nc1mirror outA
~/fable-upb-staging/cpu.sh de_item_decomp.py nc1mirror
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py outA/paired_stit_A.json \
  s3t2DE_vs_trim=... s3t2DE_vs_parent=... s3t2ES_vs_trim=... \
  s3t2PT_vs_s3trim=... s3t2PT_vs_s3l1=... s3t2PT_vs_ptacq=... s3t2PT_vs_ptfs0=... \
  s3t2PV_vs_trim=... s3t2PV_vs_s3trim=... s3t2PV_vs_s3l1=...
PYTHONPATH=... ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps_dgx.json --nc1 nc1mirror --out caps_dgx.csv
# ç DE500 for STEP3TRIM2 (same chain)
```

Token-level extracts (`gen_*.jsonl`, `genpanel_*.jsonl`) remained in
worker scratch; reproducible from the commands above.
