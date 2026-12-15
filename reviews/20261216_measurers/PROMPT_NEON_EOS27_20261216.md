# Neon High co-investigator — §26 EOS causal design, §27 DGX2 diagnostics, trait-general measurers (2026-12-16)

Role: co-investigator, not approver. Attack the designs, propose stronger
discriminating interventions, and end with per-section verdicts
(PASS / PASS-WITH-FIXES / FAIL with exact fixes). Confirm the END OF
INPUT marker and file count in your first line. Classify claims MEASURED
(inlined) vs HYPOTHESIS. No edits, no launches, no GO.

Measured background (inlined receipts): B1 replay falsified; B2-B cosine
falsified; B3 donor-share 0.25 falsified as 4k rescue with causal scope
corrected (dose reduction insufficient; TF memorisation pattern not
necessary; step/replay/TF-mismatch/EOS candidates confounded). PV4000
macro fails ≈+0.020…+0.025 in CTRL/B2B/B3, clean at CTRL@2k (+0.0007);
PV500 caps fail every arm (Δ+6…+9) while PV500 PER passes on B3.
CFG tomography: hybrid direct+indirect EOS mechanism; decoupled C15E2
rescues caps (1/100) at PER/tail cost. Split-loss: parent TF loss improves
while free-running PV degrades, in all arms.

## Part A — §26 EOS causal localisation (inlined)
H1 stop-head drift, H2 conditioning/z drift, H3 TF/free-running mismatch,
H4 acoustic-trajectory deterioration. Stage A0 reuse (artifact index,
eos_temporal_stress, weight_delta, exposure_replay), A1 EOS-head transplant
(parent head into child copy + identity parity control), A2 encoder/backbone
transplants (2x2 with A1), A3 prefix-rollout probe (force k GT frames,
release m, divergence vs horizon), A4 TF EOS audit per language.
Q1: Does the 2x2 transplant + rollout design actually separate H1-H4, or
are transplant side-effects (distribution mismatch at the seam) confounded
with locus? What control kills the seam confound?
Q2: Is A3's divergence-vs-horizon the right H3 statistic, and what is its
null (parent checkpoint same protocol)? What would falsify H3 outright?
Q3: Should A1/A2 use CTRL@4000 (worst case) or B3@4000 (half dose, no TF
memorisation pattern) as the child — which is more informative per GPU-h?
Q4: Any cheaper existing-artifact analysis (A0) that could pre-decide a
hypothesis before transplants — e.g. weight_delta group norms on out_eos
vs encoder across 500/2k/4k, eos_temporal_stress categories on PV500 caps?

## Part B — §27 DGX2 diagnostics (inlined): codec ceiling, voice-invariance
prompt_pairs, activation capture->patching, zero-shot compositional holdout.
Q5: Ordering and gating between D1-D4: is codec-ceiling-first the right
dependency, and what acceptance makes D2/D4 readouts quotable?
Q6: D3 capture sites (encoder out, conditioning, backbone x flow
timesteps, pre-EOS): sufficient to localise, or is cross-attention routing
(X-attn mass/value norms on the target token) the discriminating capture
that must be included from the start?

## Part C — trait-general measurers gap
Beyond pharyngealisation, UPB has calibrated joint probes essentially only
where identity_calib was run (its gate: >=20 tokens/class/half,
AUC>=0.90, balanced accuracy>=0.85, speaker-disjoint halves; real speech
only). STIT at the pin provides generic phonetics features and
contrast/calibration machinery; UPB encoder supports modifiers incl.
nasalized, long, pharyngealized and others (schema_v3/phonetics_v2).
Q7: Rank the missing trait-general measurers by value for cheap
incremental acquisition toward unseen languages (candidates: voicing,
quantity/gemination, nasalization, aspiration, ejectives, tone, clicks):
which two should be built first, with what panels and gates, and what
must NOT be claimed from PER or marking-only probes meanwhile?
Q8: Any instrument missing from the whole programme (section 26/27 lists)
for demonstrating acquisition + retention + composition beyond French?

Budget context: owner envelope 380 GPU-h cumulative, ~253 remaining;
§26 Stage A ≤1.5 GPU-h (DGX1), §27 ≤1.5 GPU-h (DGX2). French is a testbed,
not the destination; no checkpoint promotion is sought from either block.
