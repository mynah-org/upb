# H1KV-x — power extension of H1KV (pre-registered 2026-12-04, before generation) = roadmap U1

Why: H1KV (`PREREG_H1KV_20261204.md`, `regression/night/H1KV.txt`) read INCONCLUSIVE on 38 pairs: DID(candidate − floor)
+.184 [−.026, .385]. Owner rule: inconclusive for sample size → more independent items before training.

What: the same design and the SAME readout rule as H1KV (unchanged, `reuse_h1kv/h1kv_summary.py`, sha recorded in the
job log), over every usable calibrated q|k and zˤ|z pair: 40 existing + 58 new (`items_x.json`, built by
`h1kvx_items.py`: new pairs continue the Kabyle speaker cycle; a control text keeps one voice for all its pairs).
Generation only (no training), seed 11, host tag + Kabyle voice for the 5 systems (kab+realign, base+upb,
kab+realign_replay, kab+upb, kab+table) on the 111 new texts; host-voice cells and the old 40 pairs' Kabyle-voice
cells are reused from `H1_scores.json` / `H1KV_scores.json`.

Primary analysis: all complete pairs (expected ≈ 96). Sensitivity (descriptive, does not decide): new pairs only; and
excluding pairs whose control text was shared with a different Kabyle voice in H1.
Readings: as H1KV (V1 if DID ≥ .15 with lower CI > 0; V2/V3 if floor VE ≥ .15 with lower CI > 0 and DID upper < .15;
otherwise INCONCLUSIVE). Limits as H1KV.
