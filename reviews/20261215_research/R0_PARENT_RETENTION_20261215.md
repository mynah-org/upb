# R0 parent baseline + retention closure — 2026-12-15

Status: `PROVISIONAL` (operational PASS; scientific promotion still requires
the codec/Gate-2 closure and Neon interpretation). Zero training. Parent
generations are inference-only on checkpoints already pinned in
`R0_PRELOCK_RECEIPT_20261215.md`; panels are the frozen R0 French (n=100)
and Kabyle (146 items / 33 q / 41 k tokens) panels.

## Encoder pin resolution (per checkpoint)

| checkpoint family | training-time encoder source | generation pin used |
|---|---|---|
| FX3/FX3b, K0L/K0Lb continuations | `e01aa348…` | `e58f996` (R0R5, PASS) |
| W2-HYBRID parent | `6e078808…` | `16ceef2` (R0P7) |

R0P6 (parent at `e58f996`) failed closed with CONTRACT_VIOLATION and is
preserved as a technical failure; R0P7 at `16ceef2` passed generation on
dgx (FR) and dgx2 (FR RAW, peer checkpoint file, SHA-256 prefix
`0eedf70c…` = W2 index). Queue SCORE entries for R0P7 did not execute
(dependency BLOCKED / worker exception); scoring was completed manually
with the same validated wrappers (`preserve_score.sh` SHA `d23ad76b…`,
Kabyle `run.sh score`), so no generation was repeated.

## French: parent vs continuations (EMA, matched panel, seed 11)

Corpus PER (real-speech floor 0.178, cap rows in parens): parent W2
0.351 (2/100); FX3 500/2k/4k = 0.104/0.109/0.144 (1/1/1);
FX3b 500/2k/4k = 0.105/0.109/0.143 (1/2/4).

Paired per-sentence change (STIT paired v3, candidate − parent, 100 units):

| comparison | mean ΔPER | 95% CI |
|---|---:|---|
| FX3-500 − W2 | −0.2472 | [−0.2623, −0.2319] |
| FX3-2k − W2 | −0.2397 | [−0.2553, −0.2235] |
| FX3-4k − W2 | −0.1911 | [−0.2207, −0.1492] |
| FX3-2k − FX3-500 | +0.0075 | [−0.0013, +0.0168] |
| FX3-4k − FX3-500 | +0.0561 | [+0.0272, +0.1015] |
| FX3b-2k − FX3b-500 | +0.0073 | [−0.0028, +0.0184] |
| FX3b-4k − FX3b-500 | +0.0717 | [+0.0223, +0.1433] |

Paired files (worker-local): dgx `paired_parent_fr_dgx.json`
SHA-256 `8a2ddce6…`, `paired_fr500_dgx.json` `2249cd0b…`; dgx2
`paired_fr500_dgx2.json` `d719ba10…`.

Reading: the parent cannot realise the French panel (0.35 vs floor 0.178);
500 steps of continuation already reach 0.104–0.105 — below the
real-speech floor, which forbids a naive "acquisition complete" claim
(speaking-rate/active-duration covariate required, see R0R5 readout).
2k adds nothing detectable over 500; 4k degrades significantly in both
seeds. Retention on parent languages is **not** measured by this panel
(it is the French target panel); historical continuation readouts reported
parent PER preserved on calibrated languages, still to be re-closed under
the current contract before any promotion.

## RAW vs EMA (parent, French)

Parent RAW (dgx2, peer checkpoint): corpus PER 0.368, cap 6/100;
per-sentence mean 0.3738 vs FX3b-2k EMA 0.1127 (Δ +0.2611). Parent EMA
per-sentence 0.3527. RAW continuations were not generated in this closure;
RAW checkpoint state exists (`model` + `ema` keys verified by mmap key
listing on FX3-500), so a RAW/EMA discriminator cell is feasible when the
next training block is designed. This readout does not separate RAW/EMA
for the continuation arms themselves.

## Kabyle: parent vs continuations (calibrated q|k cells, validated, AUC 1.0)

| arm | q judged marked (33 tok) | k judged marked — false alarm (41 tok) |
|---|---:|---:|
| W2 parent EMA 8k | 0.121 [0.029, 0.242] | 0.024 [0.000, 0.081] |
| K0L EMA 2k | 0.576 [0.419, 0.742] | 0.000 |
| K0Lb EMA 2k | 0.576 [0.429, 0.742] | 0.024 [0.000, 0.081] |
| real reference | 1.000 | 0.000 |

Acquisition over parent ≈ +0.455 q-recall at unchanged false alarm.
Parent probe rescored artifacts: dgx `R0P7-W2-KAB-EMA` probe/tokens
(2026-12-15, manual `run.sh score`, rc=0).

## Gate-0 CPU forensics (STIT pinned `8b9631f`, existing WAVs, 0 GPU-h)

Energy-estimate instruments (`stit.speech_bounds` + `stit.acoustic`, not
calibrated VAD), same 100-item French panel and references:

| arm | effective speech mean (s) | trail mean (s) | phones/active s⁻¹ | RMS dBFS mean |
|---|---:|---:|---:|---:|
| Real FR | 11.43 | 0.42 | 8.27 | −26.18 |
| W2 EMA parent | 8.77 | 1.09 | 10.85 | −27.58 |
| FX3 500 / 2k / 4k | 8.67 / 9.06 / 9.24 | 0.58 / 0.68 / 0.68 | 10.92 / 10.49 / 10.34 | −27.13 / −25.79 / −23.45 |
| FX3b 500 / 2k / 4k | 8.78 / 9.01 / 9.41 | 0.70 / 0.82 / 0.69 | 10.78 / 10.51 / 10.23 | −27.25 / −26.08 / −23.40 |

Readings (hypotheses, pending core-vs-tail edit split): generated speech
is *faster* than real (phones/active ≈10.2–10.9 vs 8.27), so the
sub-floor PER is not slow hyper-articulation; effective-speech ratio
gen/real is 0.76–0.82. Trail improves from parent (1.09 s) to continuations
(0.58–0.82 s) but stays above real (0.42 s). RMS level drifts upward with
exposure (−27.1 dBFS at 500 → −23.4 at 4k, both seeds), a concrete
overexposure correlate. Clip fraction is 0 everywhere. Worker receipts:
`fr_forensics_dgx.json` / `fr_forensics_dgx2.json` under
`readout-input-r0r5/` on each worker.

## Probe P2 — where the base lives in the encoder (CPU, PXZS1–4 + W2, Kabyle panel)

`encoder_context_probe.py` (identical script SHA on both workers), RAW
weights at 2k, frozen Kabyle panel. At the encoder `out` layer, for every
checkpoint (W2 parent included): plain base readback 1.00; marked-segment
base recovery raw 0.00 but **projected 1.00 for zˤ in all five checkpoints**
(PXZS1–4 and W2). The modifier sweep at `out` collapses raw recovery by
scale 0.75 in all checkpoints identically. Small mid-layer differences exist
(e.g. PXZS1 tˤ ctx1 raw 0.62 vs W2 1.00; PXZS1 zˤ ctx1 projected 0.09 vs W2
0.64) but no wholesale encoder information loss at acquisition.

Reading (PROVISIONAL): the encoder output retains base identity linearly
once the modifier direction is removed, in the parent and in every acquired
checkpoint alike. The strength>1.0 base collapse heard in audio is therefore
**not** encoder information loss at `out`; it is downstream interpretation
(backbone conditioning / dose geometry). The discriminating next step is
activation patching (encoder outputs are already adequate; patch backbone
blocks between PXZS and W2), not encoder retraining. Worker receipts:
`p2_probe_dgx.json`, `p2_probe_dgx2.json` under `readout-input-r0r5/`.

## CFG discriminator (FX3-500 at cfg=1.0, 2026-12-15)

Same checkpoint/panel/seed at cfg=1.0 (direct `run_generate.sh`, EMA):
corpus PER 0.168 but **54/100 items hit the 240-frame cap**, vs cfg=2.0
PER 0.104 with 1/100 caps. Guidance is therefore load-bearing for stopping
in this system, not only for intelligibility. Correction (Neon review):
0.168 must not be read as "near the real floor" — total edits rise 61%
(986 → 1585) with deletions ×2.58; the decomposition receipt
(`CFG1_VS_CFG2_DECOMP_20261215.md`) carries the corrected reading. The
cap explosion at cfg=1 supports testing decoupled flow/EOS guidance in E1
(`CFG-DeltaEOS`) before any serving-threshold change. Scored with
`UPB_PRESERVE_CONDITION=upb_true_cfg1`; the queued score entry failed on
the cfg2 condition default and was completed manually, no regeneration.

## Not verified here

Parent-language retention under the current contract, codec round-trip
closure per cell, RAW continuations, K0X/K0Xb@4000 (manifest solution:
frozen Kabyle panel SHA `2b27382d…`, queued only after budget/design
decision), and any causal mechanism for the 4k degradation. No checkpoint
is promoted by this receipt.
