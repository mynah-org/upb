# Neon B1 preregistration reconciliation — 2026-12-15

Reviewer: Neon High (`gemini-4-neon-high`, effort high, read-only plan mode).
Bundle (4 files, 26,161 bytes): `PROMPT_NEON_B1_PREREG_20261215.md`.
Answer: `NEON_B1_PREREG_REVIEW_20261215.md`. Marker + count confirmed.

**Verdict: PASS-WITH-FIXES for launching Stage-1 (CTRL-11 + BAL-11) after the
6-step smokes.** All fixes were applied to `docs/SUPERVISED_TRACK.md` §22
before Stage-1 was queued (amendment commit after smokes):

| Neon finding | class | disposition |
|---|---|---|
| FR EMA 4k missing from Stage-1 eval list while stability gate requires it | CONFIRMED, FIXED | `FR EMA 4k` mandatory; 2k conditional on bracketing need; D1 horizon reworded to "by 4k (or earlier)" |
| Duration gate [0.80,1.25] vs real already fails W2 and every 500/2k arm (only degraded 4k passes) | CONFIRMED, FIXED | W2-anchored [0.85,1.15] ratio-of-means + ≥0.70 vs real |
| panel_test8 per-language CI gate and ≤3% cap gate undecidable at n=12 units (W2 itself caps 10/188) | CONFIRMED, FIXED | Macro-aggregate CI ≤+0.015 / point ≤+0.008; per-language point ≤+0.025 and CI lower ≤+0.010 with significance flag; caps gated paired vs W2 on panel_test8, absolute ≤3% only on French panel |
| D1 lacks direct BAL−CTRL contrast; single-arm stability bound tighter than cross-seed noise; split-outcome cell unspecified | CONFIRMED, FIXED | Direct paired BAL−CTRL (FR EMA 4k, RAW 4k, PV 4k); stability point ≤+0.005 and CI upper ≤+0.015; split-outcome rule pre-registered in §22.3 |
| Stage-1 budget understated (~6 → realistic 7.5–8.5 GPU-h; worst with Stage-2 ~15–17) | CONFIRMED, FIXED | §22.3 budget corrected; still inside the 30 GPU-h B1 sub-ceiling |
| Gate-0 RAW/PV numbers were in §22.1 summary but not in the inlined retention receipt | CONFIRMED, FIXED | Retention receipt now carries Gate-0 RAW/PV/K0X/forensics/P2 addenda with worker file hashes |
| Replay pool 3000 vs 2436 size confound (−18.8%) | ACKNOWLEDGED, DOCUMENTED | CTRL keeps historical 3000 verbatim as replication control; size difference recorded in §22.6 as the intentional clone price, with per-language counts logged (CTRL xh=145 vs BAL 348) |
| `--donor-share 0.5` must be explicit, not implicit default | CONFIRMED, FIXED | Both Stage-1 entries pass it explicitly; smoke configs already recorded 0.5 |
| Unpinned G1 replay manifest; encoder alignment; save-every list; worker symmetry; FR overlap | CONFIRMED, CLOSED by 0-GPU-h preflights | Replay manifest `44005561…` identical on both workers; worker `upbn/encoder.py` `e01aa348…` on both (B1 generation pin `e58f996`); save-every lists proven by historical FX3 checkpoints + RAW/EMA keys verified; STIT `8b9631f…` + script hashes identical, torch 2.10.0+cu130 recorded; FR donor-vs-panel speaker/filename/text overlap all 0 |
| B1 tests replay composition, not donor-share ratio | CONFIRMED (scope note) | Recorded in §22.6; donor-share titration stays available for B2-B |
| Teacher-forced split-loss discriminator (~0.03 GPU-h, zero trainer edits) | ADOPTED (not yet run) | Scheduled as Stage-1 evaluation add-on after trainings: flow/EOS losses on FR-train, FR-dev and per-language parent slices at saved checkpoints separates memorisation vs generation-time instability vs retention at higher precision than n=12 PER |
| French Rule-2 contrasts + codec calibration must close before D1 declares a §22.4 pass | ADOPTED | CPU parallel track during Stage-1; D1 wording distinguishes PER-acquisition from full gate pass until closed |

No finding required changing arms, parent, donor, seeds or LR. Stage-1
training was queued only after: §22 amendment committed, both 6-step smokes
PASS with outputs read, and every preflight above recorded.
