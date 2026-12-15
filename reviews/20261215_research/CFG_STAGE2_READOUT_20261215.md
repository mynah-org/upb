# CFG Stage-2 coupled arms readout — 2026-12-15 (§23, inference-only)

Arms (FX3 EMA, frozen French panel n=100, seed 11, temp 0.3, EOS thr −1.0,
cap 240): FX3-500 @ cfg 1.35 (`R0G0-FX3-500-CFG135`), FX3-500 @ 1.60
(`R0G0-FX3-500-CFG160`), FX3-4000 @ 1.50 falsifier (`R0G0-FX3-4K-CFG15`).
GEN entries PASS via queue (dgx, 19:29–19:46 UTC); SCORE entries FAILED on
the preserve wrapper's hardcoded condition `upb_true_cfg2` — recovery by
re-running the same validated `preserve_score.sh` with
`UPB_PRESERVE_CONDITION=upb_true_cfg{1.35,1.6,1.5}` (the CFG1 precedent),
no audio regenerated.

**Provenance verification (recovery legitimacy).** For all three arms:
`effective_config.cfg` = [1.35]/[1.6]/[1.5] exactly, seeds [11], temp/EOS/
max_frames identical to the CFG1 reference generation; evaluator rev
`0e369e6…`, upbn rev `e58f996bf…` identical; panel manifest SHA-256
`84284401…` identical across arms, CFG1 and the cfg=2 generations;
checkpoint SHA-256 recomputed from disk matches provenance
(FX3-500 `944c8775…`, FX3-4000 `38743164…`); 100 records / 100 wavs per arm;
generation-summary cap rates match the scored recognitions. The mismatch
was exclusively the scorer wrapper's expected condition label.

## Results vs cfg=2 on the same checkpoint (paired, seed 11, n=100)

| arm | PER (corpus) | caps | paired ΔPER vs cfg2 | tail_del items (cand vs base) |
|---|---:|---:|---|---:|
| FX3-500 @1.35 | 0.119 | 10/100 | +0.0158 [+0.0073,+0.0248] | 13 vs 11 (added premature 2) |
| FX3-500 @1.60 | 0.109 | 3/100 | +0.0050 [−0.0038,+0.0139] | 13 vs 11 (added 5, removed 3) |
| FX3-500 @2.0 (base) | 0.104 | 1/100 | — | 11 |
| FX3-4000 @1.5 | 0.148 | 5/100 | −0.0023 [−0.035,+0.027] ns | 18 vs 19 (added 5, removed 6) |
| FX3-4000 @2.0 (base) | 0.143 | 1/100 paired subset (3/200 all) | — | 19 |

Paired receipts: `cfg2_paired.json` on dgx (`readout-input-r0r5/`), computed
with `paired_recognition.py` against R0R4-SMOKE-EMA (FX3-500 cfg2) and
FX3-EMA_fr4000 (FX3-4000 cfg2, seed-11 subset of 200). Tail-del counts:
SequenceMatcher opcode alignment of recogniser ref/hyp tokens (items with
≥1 ref token after the last matched token), worker script
`cfg2_taildel.py` — indicative; tie-breaking differs from the original
Levenshtein `cfg_decomp.py`, so treat ±1–2 items as method noise.

## §23 acceptance (caps ≤2/100; tail_del +≤1; ΔPER CI-upper ≤+0.015)

- **1.35: FAIL all three** (caps 10; CI-upper +0.025; added premature 2).
- **1.60: FAIL caps** (3/100) and tail component (net +2 by this method);
  PER component passes (+0.0139 ≤ +0.015).
- **FX3-4k @1.5 falsifier: FAIL caps** (5/100); ΔPER ns. Lowering coupled
  cfg does **not** rescue the 4k checkpoint — the shared-axis story at the
  serving level is not a cfg-margin fix; consistent with the dose/
  memorisation mechanism (B2-B falsified, split-loss) rather than a
  guidance-margin defect.

Decision per §23 stop rule: **no coupled arm passes → stop coupled sweeps;
do not tune further by sweep.** Remaining Stage-2 arm is the decoupled
best (`cfg_flow≈1.5, cfg_eos=2`), still blocked exactly on implementing
that pass in `cfg_tomography.py` (pass set is TF/C22/C11/C21/C12 today)
with pure tests + symmetric deploy before queueing. Stage-1 tomography
remains the mechanistic basis (C21 rescued clean caps 7→1 of 8; high-
deletion caps 6/8 remain under every pass) — if the decoupled full-panel
arm also fails caps, escalate to training-side EOS calibration design per
§23, with donor-dose (§25 B3) as the parallel training-side variable.
Not verified: tail_del by the original Levenshtein script, multi-seed or
cross-language robustness (Stage 3, only on a Stage-2 pass — not reached).
