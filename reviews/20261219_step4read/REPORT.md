# Step-4 Arabic diagnostic readout (§56 gates) — 2026-12-19 (CPU readout, 0 GPU-h)

Diagnostic chain `SEQSTEP4AR-S23` (parent TRIM25P-S23 → CV17-ar donor,
500 steps, seed 23, full trimmed PV+DE+ES+PT replay) executed on dgx2:
15/15 entries PASS (ARFS0 pair first, outputs read: 60 wav,
`true_mode_null_fallback_rows` 60/60; TRAIN PASS 21:48Z; all GEN/SCORE
pairs PASS). Checkpoint `SEQSTEP4AR-S23/train/checkpoint_000500.pt`;
post-train AR500 gen contract: fallback 0, `requested_lang=ar` ×60.

**Status: PROVISIONAL** (new readout code this session, no second-model
review; forms pre-registered in §56/§56.1 before execution).

## Verdict (read this first)

> **Retention (PER): PASS dual-bulk vs parent AND frozen anchors on
> DE/ES/PT/PV** (all point Δ ≤ +0.0055, CI-up ≤ +0.0195).
> **AR acquisition (PER legs): PASS** (pooled 0.2919 ≤ floor+0.05 = 0.315;
> paired vs ARFS0 −0.0277, CI entirely < 0).
> **Probe legs: SPLIT** — `ʕ|ħ` strong (recall 0.969, FA 0.000);
> `q|k` FAIL (generated recall 0.074 ≈ ARFS0 0.056): no q marking on
> generated audio at the frozen threshold.
> **Caps: FAIL** — joint PV gate (pooled 7/180 > 5; seed-29 valid caps
> 5 > 3) and PT Δcaps guardrail (+3 > +2).
> **Loop companion: PASS** (Q3 catastrophic loops 0 in every arm/panel).
> DIAGNOSTIC label confirmed; **no promotion** (by design, and caps fail).

## 1. Retention dual-bulk (point ≤+0.015 AND CI-up ≤+0.020, both forms)

Bootstrap 20,000 reps, seed 20261219, paired items (`step4_readout.py`):

| contrast | pooled Δ [CI] | winsor-5% Δ [CI] | gate |
|---|---|---|---|
| DE vs parent TRIM25P-S23 | +0.0023 [−0.0054,+0.0102] | +0.0010 [−0.0064,+0.0087] | PASS |
| DE vs anchor DEACQ-S23 | +0.0041 [−0.0043,+0.0130] | +0.0029 [−0.0049,+0.0109] | PASS |
| ES vs parent | +0.0037 [−0.0051,+0.0135] | +0.0050 [−0.0020,+0.0124] | PASS |
| ES vs anchor SEQTRIM-S23 | −0.0021 [−0.0119,+0.0082] | −0.0018 [−0.0099,+0.0061] | PASS |
| PT vs parent (=108 anchor TRIM25P-S23) | +0.0055 [−0.0073,+0.0195] | +0.0048 [−0.0067,+0.0171] | PASS (pooled CI-up margin 0.0005) |
| PV500 vs parent | −0.0038 [−0.0117,+0.0042] | +0.0014 [−0.0083,+0.0109] | PASS |
| PV500 vs anchor DEACQ-S23 | −0.0079 [−0.0162,+0.0002] | −0.0077 [−0.0167,+0.0014] | PASS |

Absolute levels: DE 0.0863 (parent 0.0841, anchor 0.0822); ES 0.0927
(parent 0.0889; absolute guardrail ≤0.105 PASS; anchor 0.0948);
PT 0.2367 (parent 0.2312); PV macro 0.3129 (parent 0.3149).
ES leg per §56 Q4 form (paired vs SEQTRIM anchor primary, absolute as
guardrail only) — both readings pass here regardless.

## 2. AR acquisition

- AR500 pooled PER **0.2919**, mean-utt 0.3016 (60 rows, primary-written
  panel). Floor on the same rows (arflr): pooled 0.265, mean-utt 0.272
  ⇒ bound floor+0.05 = 0.315 / 0.322: **PASS both estimators**.
- Paired vs ARFS0 (pooled 0.3196): Δ −0.0277 [−0.0515,−0.0033] pooled,
  winsor −0.0326 [−0.0534,−0.0119]: **improvement PASS** (CI entirely <0).
- Probe legs (frozen thr=0, Kabyle L12, generated tier; `probe_recompute.py`,
  speaker-cluster B=2000):

| pair | AR500 recall [CI] / FA [CI] | ARFS0 recall / FA | Δrecall paired |
|---|---|---|---|
| ʕ\|ħ (quotable-form) | 0.969 [0.905,1.0] / 0.000 [0,0] (n=65/28) | 0.892 / 0.107 | +0.077 [0.0,+0.154] |
| q\|k (provisional-form) | **0.074** [0.018,0.149] / 0.073 (n=54/55) | 0.056 / 0.036 | +0.019 ns |
| ħ\|h (diagnostic-only) | 0.893 / 0.141 (n=28/78) | 0.750 / 0.192 | +0.143 [0.0,+0.321] |
| sˤ\|s (diagnostic-only) | 0.000 / 0.154 (n=11/26) | 0.182 / 0.115 | −0.182 (n=11) |

Reading: ʕ is realised on generated Arabic at/above the parent zero-shot
level with clean twin FA — the phonetic gain PER detects is carried
substantially by ʕ/ħ-class segments. **q is not marked on generated
audio** (0.074 vs codec-tier real-audio recall 0.819): a generation gap,
not a codec artifact; 500 steps at donor-share 0.25 (donor pool 10,074
rows, small fraction touched) does not acquire q marking — consistent
with the Kabyle q history (partial at 2,000 steps). `ħ|h` descriptively
improves over ARFS0 but stays diagnostic-only (codec REJECTED). Small
token counts (54–65 marked) bound every probe reading.

## 3. Caps (gate FAIL) + loops (PASS)

PV valid-only caps by gen-seed: s11 **0**/60, s29 **5**/60, s47 **2**/60
⇒ pooled **7/180 > 5 FAIL**; each-seed ≤3 violated at s29. Seed-11
replicate PV47↔PV500 identical 94/94 items (edits/frames) ✓.
Per-panel caps (all-items = valid for these panels): DE 5/100 (bound
≤5 PASS at bound; Δ vs parent 6 = −1 ✓), ES 0/100 ✓, PT 3/100 (≤5 ✓;
Δ vs parent 0 = **+3 > +2 FAIL**), AR 2/60. Q3 catastrophic loops:
**0 in all 14 arm/panel files** ⇒ companion PASS.

Pattern: caps remain generation-seed-sensitive Type-A tails (seed-29
spike; parent TRIM25P-S23 itself reads s29 valid caps 1, all-caps 11).
TRIM prevention holds on s11/s47 here, not s29 — same family behaviour
as step 3. The diagnostic does not promote; a step-5 design must treat
caps prevention at s29-class draws as the open mechanism (eos_repair
diagnose-first remains the candidate tool, unverified for promotion).

## 4. Provenance

Recognition files: step4/parent/ARFS0 copies dgx2→dgx hash-verified
(`source_hashes_dgx2.txt` = `dest_hashes_dgx.txt` sets; parent PV500 sha
`1e8689f6…` matches the exptrim25p §0 record). Anchors native on dgx.
Probe leg: gen wavs copied dgx2→dgx (60+60), scorer `ar_probe_score.py`
sha `acaae40d…` (== arcodec record), one-file smoke first (17 token
rows), manifests `build_probe_manifests.py` (panel sha `aa618dc7…` ✓).
Code: `step4_readout.py`, `probe_recompute.py` (this dir) — PROVISIONAL
pending independent review.

## 5. NOT verified

- Probe legs on generated audio carry the unmeasured TTS domain gap
  (codec tier was roundtripped real speech); q|k generated-tier failure
  is measured at the frozen threshold only (registry-threshold sensitivity
  not run on generated tokens).
- Dual-bulk winsorization caps each arm's per-item PER at its own 95th
  percentile (stated form here; precedent sensitivity scripts winsorized
  deltas — points agree in sign either way in this readout's analogs:
  mean-utt Δs in `step4_readout.json`).
- PV macro paired CI not gated here (reported level only).
- No listening; PER/probe numbers only.
