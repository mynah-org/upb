# M1 probe screen — PT panel (2026-12-24/25, dgx1)

Capture: `tf_probe.py` (hash 03de1d2b… deployed) on D3A3000, TF cells
ptbase/ptslow/ptfast/ptpause/pttrunc/ptsuffix/ptmismatch (100 items
each, PASS) + smoke2 PASS. Step-tagged residual capture at
L4/L8/L12/L16/L20/L23 + z_pre_eos (375 z-steps vs 374 layer-steps on
smoke item 0; analysis intersects on step tags). Analysis:
`m1_analysis.py` → `m1_pt_full.json`; MLP check `m1_mlp.py` →
`m1_mlp_pt.json`. Speaker-disjoint split (even speakers train).

Targets: manip-aware fractional progress under uniform phone-rate
assumption within the speech span (documented limit). Warp cells are
collinear with Clock by construction (clock MAE ≈0.002 on slow/fast)
— warp MAE is NOT a discriminator; terminal AUC / false-complete /
pause behaviour are.

## PT linear probes (MEASURED)

BASE-only probe, per tap (z, L4…L23): base MAE 0.068–0.131;
slow 0.105–0.128; fast 0.074–0.145; pause 0.078–0.134 (clock 0.037);
trunc 0.066–0.123 (clock 0.086).
Terminal discrimination (complete BASE vs defect cell):
- SUFFIX_SWAP AUC 0.32–0.50 across taps; false-complete at BASE-95%
  threshold 0.92–1.00.
- TARGET_MISMATCH AUC 0.32–0.48; false-complete 0.96–1.00.
Deconfounded probe (train BASE+SLOW+PAUSE): suffix AUC 0.35–0.48,
mismatch 0.35–0.48 — deconfounding does not restore specificity.

## PT MLP probes (MEASURED)

1-hidden-layer (128) MLP: suffix AUC ≤0.628 (z), ≤0.576 (L20);
mismatch AUC ≤0.586; false-complete ≥0.89 everywhere. Nonlinear
readout does not rescue content specificity on audio-side cells.

## Reading (preregistered falsifiers)

F3 (SUFFIX/MISMATCH terminal AUC <0.75) FAILS at every tap, linear
and MLP, BASE-only and deconfounded. F2: pause MAE does not beat
clock (0.078–0.134 vs 0.037) — probes partially clock-driven; a
drift-specific measure was not isolated this run. F1/F4 warp/trunc
MAE readings are collinearity-limited (see above).

## DE replication (MEASURED, same protocol)

All 7 DE cells PASS (debase…demismatch). Linear probes: suffix AUC
0.32–0.50, mismatch AUC 0.29–0.52 across taps; false-complete
0.89–1.00; deconfounded AUCs 0.33–0.51. Base MAE 0.068–0.146 by tap
(L4 best). The PT F3 falsification replicates independently in DE.

## Text-side cells (MEASURED, PT)

Manifest-level perturbations (acoustics = own GT fixed; text prefix
perturbed): pttextsuffix / pttextmismatch / pttextextend all PASS
(100 items each). BASE-only linear probes: terminal AUC vs BASE
0.29–0.49 at every tap (suffix 0.42–0.48, mismatch 0.29–0.49);
false-complete 0.94–1.00. With acoustics fixed, hidden states still
do not register text-plan divergence — the probe reads the fed
acoustics. Text-side specificity (the induction-(a) killer gates)
also fails on the frozen backbone.

## DEV screen (stit.ctc_completeness/0 on ES cache, MEASURED)

Cache: 241 ES items × battery-v4 variants (worker CPU recogniser
forwards). DEV-A (118 items) calibration / DEV-B (121) held-out:
- Leg AUCs A/B: tail_margin 0.989/0.982; extra_tail_llr 0.926/0.918;
  internal_del_llr 0.550/0.582; extra_insert_llr 0.590/0.569;
  p_complete vs TRUNC 0.999/0.982 (comparator).
- tau_term feasible on DEV-A (1.695 nats); tau_omit/tau_tail/
  tau_insert infeasible (no threshold meets recall≥0.90 with tier
  gates) → conjunctive verdict does not lock; DEV-B tiers not tuned.
Reading: terminal + appended-content legs are informative on real
audio; internal-omission leg at phone n=2,3 spans is near chance
(2-phone excisions at/below the recogniser floor, PER 0.122).
Word-span re-screen (caller spans from IPA words) running on the
same cache — pending at receipt time.

## Rank-0 forensics (0 GPU-h, Neon branch review)

- Direct counterfactual classifier (terminal h_t, speaker-disjoint):
  TEXT_MISMATCH AUC 0.845 vs length-only 0.509; TARGET_MISMATCH
  0.879 vs 0.453; TEXT_SUFFIX 0.628 vs 0.509; SUFFIX 0.693 vs 0.500.
  Per the Neon decision rule (≥0.80 and +0.15 over length), full-
  mismatch divergence information IS present in frozen h_t:
  Level I-c is NOT closed by the BASE-trained probe failures.
- Paired relative L12 distance base-vs-textmismatch: median 0.61
  (n=100); prefix wordcount diff median −0.5 (no length artifact).
  Step tags benign (z 0..374, layers 1..374; intersection retains
  terminal step). The AUC≈0.29 inversion is an OOD-shift effect.
- Frozen eos_head terminal logits (paired vs base): TRUNC −0.32
  (suppression preserved, §66-consistent), TEXT_MISMATCH +0.05,
  RATE_SLOW +0.40, suffix cells +0.43…+0.61. No false firing on
  text mismatch; no contradiction with §66 content-coupling.

## Variant-(a) frozen screen (CPU, existing captures)

2-channel head (p_hat ridge on on-track cells; m_hat logistic/MLP
frame-level with counterfactual training), held-out speakers:
- m_hat terminal AUC: TEXT_MISMATCH 0.955–0.987, TARGET_MISMATCH
  0.947–0.981 (pass ≥0.90); TEXT_SUFFIX 0.71–0.72, frame AUC
  0.58–0.66 (weak).
- p_hat gates FAIL: TEXT_SUFFIX post-divergence advance 0.22–0.26
  (gate ≤0.08); TEXT_MISMATCH max p_hat median ~1.08 (gate ≤0.20).
Verdict: PARTIAL — divergence channel works terminally on full
mismatch; progress channel remains acoustics-bound. No serving use
(preregistered BLOCK conditions apply); free-running read-only
evaluation is the next (a) step, not deployment.

Scope (exact, after forensics): Level I-a (explicit cursor readable
without counterfactual training) is FALSIFIED on frozen D3A3000 for
linear and MLP readouts, audio-side and text-side, PT+DE. Level I-c
is NOT closed: direct counterfactual classification shows full-
mismatch divergence information in terminal h_t (AUC 0.845/0.879 vs
length ≈0.5), and the variant-(a) m channel passes terminal gates
on full mismatch while its p channel fails its gates. NOT concluded
(binding never-conclude list): learnability (Level II untouched);
M3; TF EOS content-coupling (§66/D4, forensics-consistent).
Next per Neon branch review: M3 soft-DP feasibility (~1–1.5 GPU-h);
Level-II (c) design-only pending R_oracle + owner GO; M2 patching
and narrow (b) closed.
