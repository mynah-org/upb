# D3a/D3b harvest notes (2026-12-21T01:30Z, partial)

## S62-04 — endpoint panel generations pointed at checkpoint_002000

D3a/D3b builders cloned B3b (2000-step) panel GEN entries; the
endpoint cells (AR3000-labelled etc. in the first readout) actually
generated from `checkpoint_002000.pt`. Proof: endpoint probe token
files byte-identical to C2000 curve cells (md5 equal both arms);
GEN commands carry `checkpoint_002000.pt`. All first-pass "endpoint"
readouts/probes are therefore **@2000-step retrain measurements**,
relabeled in this report; **true @3000 endpoints were enqueued as
fix entries** (…3000-GEN/SCORE + PV473K, checkpoint_003000 asserted,
preflight-clean) on both workers 2026-12-21T01:23Z. Dose plateau
judgement is **deferred** until the fix cells land. Curve points
C500/C1000/C2000/C2500 are valid (own checkpoint targets; C2500
token files differ from C2000).

## Valid measurements so far

Panels @2000 (retrain, corrected_readout v2, sha c4cb7d42…):
- D3a@2000: AR pooled 0.2685, AR criterion PASS, PT dual PASS
  (−0.0029), DE/ES dual PASS, PV valid PASS.
- D3b@2000: AR pooled 0.2798, AR PASS, PT dual PASS (−0.0138),
  DE/ES PASS, PV PASS. (Context-expanded PT replay: PT retention
  delta vs parent more negative than D3a by ~0.011 pooled —
  directional, CI-overlap caution applies.)

q|k probe (ar_probe_score acaa e40d…, tokens in probe_tokens/):
parent ARFS0 rec .056 AUC .485 FA .036 | R1 s11@2000 .352/.852/.055
- D3a curve judged recall: C500 .167, C1000 .222, C2000 .407,
  C2500 .500 (AUC .579/.663/.813/.876, FA .055–.073); @2000-retrain
  ΔCI95 [+.204,+.500].
- D3b curve: .130/.204/.370/.500 (AUC .547/.688/.876/.913,
  FA .018–.091); @2000 ΔCI95 [+.156,+.489].
- ʕ|ħ retained everywhere (rec .92–.97, AUC .98–1.0).
Reading: dose still rising at 2500 on both arms; D3a≈D3b on q at
matched steps (differences ≤ retrain noise); context expansion
shows in PT retention, not q. @3000 verdict pending fix cells.

## Still running at note time

- Endpoint-fix GEN/SCORE (12+12) + §62 generations (8+4) queued
  both workers; watchers armed.
- EOS dumps: R1B (dgx), D3AR1-C1000/2000/3000 (dgx), D3BR1-C3000
  (dgx2) — diagnose after dumps complete.
- Curve SCORE entries BLOCKED (expect-glob labels) but wavs
  complete (60/60 verified); probe scoring read wavs directly.

## Files

d3a_corrected2.json / d3b_corrected2.json (@2000, mislabel corrected
here), probe_tokens/*_tokens.jsonl, d3_probe_delta.json.
