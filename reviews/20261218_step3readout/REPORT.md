# Step-3 cumulative readout (SEQSTEP3-S23) + EXP ç|x contrast readout — CPU only (2026-12-18)

Two readouts in one CPU-only pass. No GPU job queued; no queue entry created or
modified; no manual `preserve_score.sh` was needed (every needed recognition
file was produced by a PASS queue entry and read here — §A0/§B0). All analysis
Python ran on the workers via `~/fable-upb-staging/cpu.sh` after
`cd ~/upb && . standalone/env.sh` (the `$STAGE` alias is unset there;
`~/fable-upb-staging` is the deployed staging root, `$UPB_STAGE` in prior
readouts). Worker writes were scratch only (`/tmp/step3readout20261218/` on
dgx and dgx2). Scripts copied to scratch were SHA-256-verified identical to
the local copies (§Appendix). Deliverables in this dir: this report,
`analyze_step3.py`, `exp_sanity.py`, `summary.json`, `unpaired.csv`,
`paired_de.csv`, `paired_es.csv`, `paired_pt.csv`, `paired_pv.csv`,
`telemetry_rows.csv`, `paired_stit.json`, `paired_stit_pv.json`,
`exp_sanity.json`, `paired_stit_exp.json`, `cx_sensitivity.csv` (EXP sweep +
paired), `apply_exp_*_*.json`, `gen_exp_*.summary.json`.

**Status: PROVISIONAL.** A is a single-seed (s23) diagnostic cumulative chain
(§49: "promotion still requires the §37-family gates on the step-3 checkpoint
itself"). B uses the ç|x chain as independently reviewed in
`reviews/20261218_cxreview/REPORT.md` (recall QUOTABLE; absolute FA at n=70
NOT quotable as a promotion gate; paired-with-CI is the quotable form) —
the EXP panel (210 x tokens) is exactly the cxreview §6 remedy, with the
primary rule locked by preregistration §49 before scoring.

---

# A. SEQSTEP3-S23 — third cumulative step DE→ES→PT (dgx2)

## A0. Scoring state

All nine SEQSTEP3 entries PASS on dgx2: TRAIN, DE500-GEN/SCORE, ES500-GEN/
SCORE, PT500-GEN/SCORE, PV500-GEN PASS **2026-12-18T01:02:48Z**, PV500-SCORE
PASS **01:05:05Z**. PV `recognition.json` therefore present and scored (not
pending): the tasking's wait-check condition was met by the queue itself
before any watcher was needed. No manual scoring was performed.

Preliminary unpaired tasking numbers **verify exactly** from the artifacts:
DE pooled PER 0.0798 caps 5, ES 0.0872 caps 2, PT 0.2410 caps 3
(`unpaired.csv`).

## A1. Config verify (from `SEQSTEP3-S23/train/config.json`, this run)

| field | value | expected (tasking/prereg §49) |
|---|---|---|
| `replay_languages` | `en,it,hi,xh,yo,sw,cs,de,es` | incl. `de,es` ✓ |
| `replay_rows` | **2824** | 2824 EXPECTED (`reviews/20261218_step3prep` §2) ✓ |
| `replay_rows_by_language` | cs 340, **de 484**, en 327, **es 241**, hi 284, it 373, sw 360, xh 70, yo 345 | de/es present ✓ |
| `donor_rows` / `donor_language` | **194** / `pt` | 194 ✓ |
| `anchor_vel_weight` (λ_vel) | **1.0** | 1.0 ✓ |
| `anchor_vel_null_prob` | 0.0 | 0.0 ✓ |
| `anchor_eos_weight` | 0.01 | 0.01 ✓ |
| `anchor_z_weight` | 0.0 | 0 ✓ |
| `donor_share` / `seed` / `steps` | 0.25 / 23 / 500 | ✓ |
| parent | `SEQQDEREPLAY-S23/train/checkpoint_000500.pt`, EMA, sha256 **`3f60f3521a3d8ceedfaa1e6536d6373fe51160bb325a754990ee123d7e756d15`** | `3f60f352…` ✓ |
| replay manifest | `staging-step3/replay_dees.jsonl` sha `b415a6e4…` | matches step3prep receipt ✓ |
| donor manifest | `pt_dose/R1.jsonl` sha `e86516cf…` | ✓ |

All checks pass exactly. Trainer-effective counts match the step3prep
EXPECTED values (2824 replay rows = step-2's 2583 + ES 241; PT donor 194 =
196 − 2 singleton-speaker drops).

Telemetry (context, MEASURED): late (step ≥50) median
`anchor_vel_weighted_ratio` 0.00848 (step-3) vs 0.00899 (step-2 parent) —
same aggregate anchor dose, as designed (`telemetry_rows.csv`).

## A2. Paired retention vs step-2 parent (SEQQDEREPLAY-S23)

Primary CIs: deployed STIT paired tool (`experiments/nc1/paired_recognition.py`,
percentile bootstrap, 10000 reps); independent bootstrap in
`analyze_step3.py` (20000 reps, seed 20261217) agrees to ≤0.0003 on every
contrast. Units = sentences; coverage 1.000 both sides throughout.

| panel | step-3 mean PER (pooled) | parent mean PER (pooled) | paired Δ 95% CI (STIT) | units W/T/B | caps step-3/parent |
|---|---|---|---|---|---|
| DE500 | 0.0831 (0.0798) | 0.0854 (0.0815) | **−0.0023 [−0.0081, +0.0034]** | 37/14/49 | 5 / 1 |
| ES500 | 0.0911 (0.0872) | 0.0896 (0.0868) | **+0.0015 [−0.0073, +0.0094]** | 51/13/36 | 2 / 0 |

Reading (MEASURED):
- **DE retention: PASS under the §37-family analog bound** (point ≤ +0.015
  and CI-upper ≤ +0.020): point −0.0023, CI-upper +0.0034 — margins 0.0173 /
  0.0166. DE PER is at parent parity on this panel/seed (CI straddles 0;
  parity-within-noise, not proven equivalence).
- **ES retention: PASS under the same analog bound**: point +0.0015,
  CI-upper +0.0094. Small nominal worsening, not significant (sign p 0.133);
  equivalence to parent is NOT established (CI includes −0.007).
- Cap-side costs are the visible debit: DE caps 5 vs parent 1 (4 sentences
  worse / 0 better at cap, sign p = 0.125 — not significant at n=100), ES
  caps 2 vs 0. Neither is a PER regression; both are item-count level.

## A3. PT acquisition

Step-3 PT500: pooled PER **0.2410**, mean-utterance 0.2416, caps 3/100,
valid language, COMPLETE.

References and sources:
- **Real-speech floor 0.223–0.229**: `docs/SUPERVISED_TRACK.md` §39 (line
  2014, "valid floor (0.223-0.229)"). The underlying floor receipt was not
  re-derived in this readout (NOT verified beyond the §39 statement);
  directionally corroborated here by PTACQ-S11's pooled 0.2255 on the same
  panel/worker (§A3 table).
- **PTACQ-S11 direct acquisition** (W2 parent, same PT donor/panel,
  dgx2 `PTACQ-S11E500-EMA` recognition, measured here): pooled 0.2255,
  mean-utt 0.2268, caps 1/100.
- **FS0-analog control** (dgx2 `PTFS0-S11E500-EMA` recognition, measured
  here): pooled 0.3654, mean-utt 0.3640, caps 3/100 — matching the §39 W2
  zero-shot figure 0.367 (caps 3/100) and §42 stage-0 W2 0.364.

| contrast (paired, 100/100 units, coverage 1.000) | Δ mean PER 95% CI (STIT) | caps step-3/ref |
|---|---|---|
| step-3 PT vs PTACQ11 direct reference | **+0.0148 [+0.0027, +0.0269]** | 3 / 1 |
| step-3 PT vs PTFS0 control | **−0.1224 [−0.1409, −0.1037]** | 3 / 3 |

Reading (MEASURED):
- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  0.2416 ≤ 0.223+0.05 = 0.273 (margin 0.031; also ≤ 0.229+0.05 = 0.279).
  Paired vs FS0/zero-shot CI entirely below 0 (−0.1224, CI < 0) ✓.
- PT is acquired essentially to the direct-acquisition level, at a small
  measured cost vs the dedicated PTACQ11 arm (+0.0148, CI entirely above 0).
  That contrast bundles parent (cumulative DE→ES vs W2), seed (23 vs 11) and
  the joint replay/anchor recipe, so it is reported as a reference gap, not
  attributed to any single factor. Caps are not a PT problem here (3/100,
  same as FS0, vs PTACQ's 1).
- Promotion caveat from §39 stands unchanged: "PER alone never promotes";
  the PT nasal contrast cell remains the blocker (ptnasal calibration
  INCONCLUSIVE there), and §49 labels this step diagnostic.

## A4. PV panel vs step-2 parent

PV500 scored (188 items / 94 units; valid = cs, en, it, sw, xh; hi, rw, yo
invalid — identical set in both arms).

| scope | paired Δ vs parent (STIT) | caps step-3 / parent |
|---|---|---|
| Macro (valid langs, unweighted) | **−0.0024**, CI-upper **+0.0088** (own stratified bootstrap +0.0085) | — |
| Pooled valid (120 items) | −0.0024 [−0.0144, +0.0088] | **5 / 3** |
| Pooled all-lang (188 items) | −0.0015 [−0.0108, +0.0077] | 14 / 12 |

Per-language Δ (valid): cs +0.0095, en +0.0059, it −0.0003, sw −0.0116,
xh −0.0155 — all CIs straddle 0 at 12 units.

Reading (MEASURED):
- **PV macro: PASS under the §37 analog bound** (CI-upper ≤ +0.020):
  upper +0.0088, margin 0.0112. PV PER retention is intact.
- **Caps: valid-only 5 vs parent 3** (en 3, xh 2 vs parent en 1, xh 1);
  all-lang 14 vs 12 (yo 9 in both). Against the §37 ≤3 analog this is a
  **FAIL by two items** — the same sole caps clause that failed the s11
  DE-replay screen at 5. It is not an explosion (+2 items over the parent on
  either definition; sentence-wise 3 worse / 1 better, p = 0.625), but the
  bound as written is exceeded and is reported as such.

## A5. Cumulative verdict (step 3)

**Does step-3 retain DE+ES while acquiring PT? On the preregistered §49
readout quantities: YES for PER retention/acquisition, with cap-side and
scope qualifications.**

| §49 quantity | result | analog bound | verdict |
|---|---|---|---|
| DE retention ΔPER vs step-2 | −0.0023 [−0.0081, +0.0034] | point ≤+0.015, CI-up ≤+0.020 (§37 form) | **PASS** |
| ES retention ΔPER vs step-2 | +0.0015 [−0.0073, +0.0094] | same analog | **PASS** |
| PT acquisition | 0.2416 mean-utt; vs floor 0.223–0.229 within 0.05 ✓; vs FS0 −0.1224 CI<0 ✓ | §39 gate form | **PASS** |
| PV macro Δ vs step-2 | −0.0024, CI-up +0.0088 | CI-up ≤+0.020 (§37 form) | **PASS** |
| PV caps valid-only | 5 (parent 3) | ≤3 (§37 form) | **FAIL by 2** |
| Caps explosion? | DE 5/100, ES 2/100, PT 3/100, PV-valid 5/120 items | — | **No explosion** on any panel |

Evidence class: MEASURED on this single s23 chain/panels. Scope limits
(binding): (i) DE/ES retention CIs straddle zero — retention *within the
analog bounds* is shown, equivalence to the parent is not; (ii) the
ç|x cell was **not** run on step-3 DE generations in this readout, so DE
retention here is PER-level only (ç retention NOT verified); (iii) PT
promotion remains blocked by the uncalibrated nasal cell (§39) and by §49's
own "diagnostic" label — no §37-family gate was re-run on the step-3
checkpoint itself; (iv) DE caps 5 vs 1 and PV valid caps 5 vs 3 are real
cap-side costs inside otherwise-clean PER numbers.

---

# B. EXP ç|x contrast on the 274-file EXP panel (dgx)

Arms/generations: parent **EXPDACQ-S11-EMA** (DEACQ-S11 checkpoint) and arm
**EXPSEQDEREPLAY-S11-EMA** (SEQDEREPLAY-S11 checkpoint), both EMA, seed 11,
generations at `exp/nc1/EXP*-EMA/gen_expde274/` on the locked EXP panel
(`~/upb-runtime/staging-exp/exp_de274.jsonl`, 274 files, cxreview §5/§6).
Primary rule (locked prereg §49): codec calibration
`calib_codec_de_cx.json`, threshold **−3.7168**; real rule −3.8497 as
sensitivity. Absolute cell on EXP: recall ≥0.95 (≥585/615 ç) AND FA ≤0.05
(≤10/210 x), judged on **selected** denominators (cxreview §6.4) — read =
selected on both arms here (§B2), so selected- and read-denominator shares
coincide numerically; both are reported regardless.

## B0. Scoring state

All four EXP entries PASS on dgx: EXPDACQ GEN 00:48:26Z / SCORE 00:56:01Z;
EXPSEQ GEN PASS **01:04:31Z** (274/274 wavs), SCORE PASS **01:12:22Z**.
The single ≤600 s wait-check found `recognition.json` at 01:12:29Z. No
manual scoring; no generation repeated.

## B1. Recognition sanity (both arms, 274 files)

Both arms COMPLETE, seed 11, `de` valid, 274/274 items, coverage 1.000 vs
each other, 0 only-one-side items (`exp_sanity.json`, `paired_stit_exp.json`):

| arm | pooled PER | mean-utt PER | caps |
|---|---|---|---|
| EXPDACQ parent | 0.0871 | 0.0913 | 3/274 |
| EXPSEQ arm | 0.0834 | 0.0864 | 3/274 |

Paired PER (arm − parent, 274 units): **−0.0049 [−0.0097, −0.0003]**
(own bootstrap and STIT tool agree; sign p 0.266; caps 3 vs 3, both-cap 1).
The arm is nominally better on EXP PER; caps identical. NO_EVIDENCE and
coverage counts for the contrast tokens are in §B2 (recognition-file token
level is the exporter's, not the PER scorer's).

## B2. Contrast export + coverage contract

Identical chain to the cxreview audit: `make_panels.py gen` joins 274/274
wavs per arm to `exp_de274.jsonl` (0 wav-without-row, 0 row-without-wav);
`contrast_export.py --pairs "ç:x"` (pinned xlsr-53 snapshot `2c733782…`,
STIT pin `8b9631f`, neutral ç→x timing token) reads **825/825 selected
tokens (coverage 1.000)** in both arms — ç 615/615, x 210/210, exactly the
cxreview §5 text-side counts; 255/274 files ok, 19 no-token files, 0
abstentions (`gen_exp_*.summary.json`). `identity_calib.py apply` and the
independent `sens_cx.py` feature port agree on every judged count below
(parent codec 602/5, real 602/12; arm codec 610/4, real 610/6).

Coverage contract (cxreview §6.4; `cx_sensitivity.csv` `diag` rows) —
primary shares on **selected** denominators throughout (read = selected
here, so selected- and read-denominator shares are numerically identical):

| arm | seg | selected | read | unread | NO_EVIDENCE | files | speakers | tokens in cap files |
|---|---|---|---|---|---|---|---|---|
| EXPDACQ parent | ç | 615 | 615 | 0 | 2 | 238 | 16 | 6 (3 files) |
| EXPDACQ parent | x | 210 | 210 | 0 | 2 | 133 | 15 | 3 (2 files) |
| EXPSEQ arm | ç | 615 | 615 | 0 | 2 | 238 | 16 | 4 (3 files) |
| EXPSEQ arm | x | 210 | 210 | 0 | 4 | 133 | 15 | 1 (1 file) |

All rows `status=ok` (0 other). NO_EVIDENCE tokens (p(ç) below the 0.001
floor in-window) stay in the selected denominator and are never judged.
Worst-case bounds collapse to the point shares (unread = 0). Cap-item
tokens judged at the real threshold: ç 5/6 (parent), 4/4 (arm); x 0/3
(parent), 0/1 (arm) — cap items carry no FA tokens on either arm, so no
cap-exclusion changes any verdict below. x concentration (text-fixed,
identical both arms): 133 files, max 4 x tokens/file, 15 speakers, top
speaker 27/210 = 12.9%.

## B3. Absolute + paired dual reporting (cxreview §6)

Absolute cell on EXP (selected denominators; recall ≥0.95 ⇔ ≥585/615,
FA ≤0.05 ⇔ ≤10/210):

| arm | rule | ç recall | x FA | absolute cell |
|---|---|---|---|---|
| **EXPSEQ arm** | **codec −3.7168 (PRIMARY)** | **610/615 = 0.9919 PASS** (25 tok over min) | **4/210 = 0.0190 PASS** (6 tok under max) | **PASS both legs** |
| EXPSEQ arm | real −3.8497 (sensitivity) | 610/615 = 0.9919 PASS | 6/210 = 0.0286 PASS | PASS both legs |
| EXPDACQ parent | codec −3.7168 (PRIMARY) | 602/615 = 0.9789 PASS (17 tok over) | 5/210 = 0.0238 PASS (5 tok under) | PASS both legs |
| EXPDACQ parent | real −3.8497 (sensitivity) | 602/615 = 0.9789 PASS | **12/210 = 0.0571 FAIL** (2 tok over) | FA FAIL |

Paired vs parent (EXPSEQ − EXPDACQ, common-read tokens = all 615 ç / 210 x;
McNemar exact; file/speaker cluster bootstrap 20000 reps, seed 20261218 in
`sens_cx.py`; `cx_sensitivity.csv` `paired` rows):

| seg | rule | Δ share (discord. arm-only/parent-only) | McNemar p | file-cluster 95% CI | speaker-cluster 95% CI |
|---|---|---|---|---|---|
| ç recall | codec (primary) | **+0.0130** (+8 tok; 11/3) | 0.0574 | [+0.0016, +0.0253] | [−0.0018, +0.0314] |
| ç recall | real | +0.0130 (11/3) | 0.0574 | [+0.0016, +0.0255] | [−0.0017, +0.0316] |
| x FA | **codec (primary)** | **−0.0048** (−1 tok; 3/4) | 1.0 | [−0.0300, **+0.0196**] | [−0.0274, **+0.0227**] |
| x FA | real | −0.0286 (−6 tok; 4/10) | 0.1796 | [−0.0642, +0.0048] | [−0.0726, +0.0146] |

Reading (MEASURED counts/deltas):
- **Absolute (primary codec rule): both arms PASS both legs on EXP** — the
  eval100 pathology (parent failing the absolute FA leg) does not reproduce
  at n=210 under the locked primary rule. Under the real-rule sensitivity
  the arm still passes (6/210) and the parent fails FA by 2 tokens (12/210):
  rule choice still moves the *parent's* absolute verdict, exactly the
  cxreview F1 pattern, now at 2-token scale instead of 1–3 tokens at n=70.
- **Paired retention (primary): no measurable FA degradation.** ΔFA is
  −1 token (p = 1.0) with both cluster-CI uppers far under +0.05
  (+0.0196 file / +0.0227 speaker); recall Δ is +8 tokens with CI lowers
  ≥ −0.0018. Against the cxreview §6.2 *proposed* paired bounds (ΔFA point
  ≤ +0.01 and both CI-uppers ≤ +0.05; recall Δ point ≥ −0.02 and CI-lowers
  ≥ −0.05) the arm satisfies every clause under the primary rule — and also
  under the real sensitivity (ΔFA uppers +0.0048/+0.0146). Those §6.2 bounds
  were a proposal in the review (§49 locked the absolute thresholds and the
  dual-reporting form, not the §6.2 numbers), so this is reported as
  "satisfies the proposed form", not as a locked-gate PASS.
- Concordance: arm EXP PER is also nominally better than parent (§B1,
  −0.0049), so the contrast result is not bought with general DE quality.

## B4. Threshold sensitivity ±0.3 (flip points only, no branching)

Grid: ±0.30 around each fitted threshold (step 0.05) + swapped-half points,
cell = recall ≥0.95 AND FA ≤0.05 on selected denominators
(`cx_sensitivity.csv` `sweep` rows). Recall never binds: ç judged stays
598–610/615 (≥0.972) across the whole grid for both arms. All movement is
the FA leg. First passing grid threshold and window pass counts:

| arm | primary (codec) window | real-rule window |
|---|---|---|
| EXPDACQ parent | first pass **−3.8168** (codec−0.10); FAIL at codec−0.30…−0.15 (15 x at −4.0168 → 10 x at −3.8168); passes 9/13 pts | first pass −3.7997 (real+0.05); FAIL at real t itself (12 x) and below; passes 6/13 pts |
| EXPSEQ arm | first pass **−3.9168** (codec−0.20); FAIL only at codec−0.30/−0.25 (14 x at −4.0168); passes 11/13 pts | first pass −3.8997 (real−0.05); FAIL at real−0.30…−0.10; passes 8/13 pts |

Swapped-half points (−2.6355 real-fit1, −2.1868 codec-fit1): both arms pass
with x judged 0–1/210, ç 598–606/615.

Flip-point facts (reported, not branched on): the parent's absolute verdict
flips **inside** the primary rule's ±0.3 window and inside the codec
speaker-bootstrap interval estimated by cxreview ([−3.8610, −2.9358]): it
passes at the point threshold −3.7168 (5/210) and fails at −3.8668 (13/210).
The arm's flip (−3.9168) sits **below** that bootstrap interval: the arm
passes at both fitted thresholds and at every grid point from codec−0.20
upward. Under cxreview §6.3's proposed form ("if the absolute verdict flips
inside the primary rule's speaker-bootstrap interval, the cell verdict is
INCONCLUSIVE by rule"), the parent's EXP absolute cell would read
INCONCLUSIVE and the arm's PASS would stand — stated as the §6.3-form
reading for the coordinator, not applied here as a locked gate.

---

# C. NOT verified / limits (both readouts)

- **No listening** in either readout; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-roundtripped
  domain gap for the codec rule remains unmeasured (cxreview F5).
- A: single s23 chain; DE/ES CIs straddle zero (retention within analog
  bounds, not equivalence). ç|x cell NOT run on step-3 DE generations —
  DE retention is PER-level only. PT floor 0.223–0.229 taken from §39's
  statement; its underlying real-speech receipt was not located/re-derived
  here (PTACQ11's measured pooled 0.2255 on dgx2 is corroboration, not the
  floor itself). §39's nasal-cell promotion block and §49's diagnostic
  label are unchanged by this readout. Recognition files taken as produced
  by PASS queue entries; checkpoint hashes beyond config parentage not
  re-verified; §37-family analog bounds are the preregistered form for the
  step-2 family, applied to step-3 by analogy (§49 defines the readout, not
  new numeric gates).
- B: EXP generations scored as produced (all four entries PASS; panel joins
  274/274 both arms). Speaker-cluster CIs rest on 15–16 speakers (coarse
  percentile bootstrap — cxreview §8). McNemar assumes token independence
  given discordance; cluster CIs are the companion. The §6.2 paired bounds
  and §6.3 flip rule are cxreview proposals, not §49-locked gates; §49
  locked the primary rule (codec −3.7168) and the absolute thresholds.
  Threshold bootstrap interval quoted from cxreview §3.2 (same calib files);
  not re-estimated on EXP tokens. Token-level extracts stayed in worker
  scratch (removed with it; reproducible from Appendix commands).
- Worker scratch `/tmp/step3readout20261218/` on dgx/dgx2 (only copied
  scripts/extracts; no deployed tree touched) was removed after readout and
  verified absent; nothing outside the scratch dirs and this deliverable
  dir was written.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx/dgx2 `/tmp/step3readout20261218/` (scripts + calib copies from
this repo, SHA-256 verified identical to local: `contrast_export.py
8c029a0b…`, `make_panels.py d34fd0b2…`, `sens_cx.py 7bcf8c48…`,
`calib_codec_de_cx.json ee3ab2b5…`, `calib_de_cx.json 4c1b232e…`; deployed
`identity_calib.py 4a9628a7…` identical local≡dgx). No deployed tree touched.
PV/EXPSEQ completions were queue-produced; the only waits were single
label-only file-presence checks (EXPSEQ wait-check ≤600 s, found 01:12:29Z).

```
# dgx2 (A): own paired readout + STIT cross-check (two runs: PV pending, then PV scored)
$C analyze_step3.py ~/upb-runtime/exp/nc1 /tmp/step3readout20261218/out2
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $C ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/step3readout20261218/paired_stit.json \
  step3DE_vs_step2parent=... step3ES_vs_step2parent=... \
  step3PT_vs_ptacq11=... step3PT_vs_ptfs0=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $C ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/step3readout20261218/paired_stit_pv.json step3PV_vs_step2parent=...

# dgx (B): sanity + exports + calib apply + sensitivity
$C exp_sanity.py ~/upb-runtime/exp/nc1 /tmp/step3readout20261218/out
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $C ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/step3readout20261218/out/paired_stit_exp.json expseq_vs_expdacq=...
$C make_panels.py gen ~/upb-runtime/staging-exp/exp_de274.jsonl \
  ~/upb-runtime/exp/nc1/<EXP_ARM>-EMA/gen_expde274/wav genpanel_exp_<arm>.jsonl
$C contrast_export.py genpanel_exp_<arm>.jsonl gen_exp_<arm>.jsonl --pairs "ç:x" \
  --condition generated --role generated --model-name exp_de_<arm>_s11 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out gen_exp_<arm>.summary.json
$C ~/upb/experiments/r9/next/identity_calib.py apply apply_exp_<arm>_codec.json \
  calib_codec_de_cx.json "ç,x" <name>=gen_exp_<arm>.jsonl --one-vs-rest
$C ~/upb/experiments/r9/next/identity_calib.py apply apply_exp_<arm>_real.json \
  calib_de_cx.json "ç,x" <name>=gen_exp_<arm>.jsonl --one-vs-rest
$C sens_cx.py sweep --out cx_sensitivity.csv \
  --arm expdacq_parent=gen_exp_parent.jsonl:<parent recognition.json> \
  --arm expseq_arm=gen_exp_arm.jsonl:<arm recognition.json>
$C sens_cx.py paired --boot 20000 --out cx_sensitivity.csv \
  --pair expseq_vs_expdacq=gen_exp_arm.jsonl@gen_exp_parent.jsonl
```

No cross-worker JSON copy was needed: every recognition file was read by
analysis running on the worker that produced it (A entirely on dgx2, B
entirely on dgx). Token-level extracts (`gen_exp_*.jsonl`) remained in worker
scratch; reproducible from the commands above.
