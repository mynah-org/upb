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
do not tune further by sweep.** The remaining Stage-2 arm is the decoupled
best (`cfg_flow≈1.5, cfg_eos=2`) — implemented and read out below;
Stage-1 tomography remains the mechanistic basis (C21 rescued clean caps
7→1 of 8; high-deletion caps 6/8 remain under every pass).

**Decoupled arm C15E2 (cfg_flow 1.5, cfg_eos 2.0), added after the coupled
readout.** Pass implemented in `cfg_tomography.py` (opt-in `C15E2`, sentinel
9006; Stage-1 five-pass schedule unchanged), deployed symmetric, one entry
(`SA-CFG2-DGX-FX3500-C15E2-TOMO`) PASS on dgx; scored by the same manual
preserve recovery (`UPB_PRESERVE_CONDITION=upb_true_cfg9006`; instrument.json
records the pass spec, evaluator config temp/EOS/seed identical). Result on
FX3-500 full panel: **PER 0.112, caps 1/100**; paired vs cfg2 ΔPER
**+0.0089 [+0.0019,+0.0161]** (CI-upper > +0.015, sign p=0.0375);
tail-del items 18 vs 11 baseline by the SequenceMatcher method
(added premature 8, removed 1). §23 acceptance: caps PASS, PER component
FAIL (marginal), tail component FAIL — **C15E2 does not pass either**.
Mechanistically the decoupled arm fully rescues caps (flow guidance 1.5
suffices for trajectory, EOS guidance 2.0 for stopping) at a real PER/tail
cost, consistent with the Stage-1 hybrid reading.

**Stage-2 conclusion:** all arms fail acceptance → stop per §23; escalate to
training-side EOS calibration / donor-dose design (§25 B3, Neon-validated
PASS-WITH-FIXES). Stage 3 is not reached — no arm won. Not verified:
tail_del by the original Levenshtein script (method noise ±1–2 items; the
+8 margin exceeds it), any serving change (none authorised).
