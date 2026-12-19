# Neon #13 reconciliation — 2026-12-19 (coordinator)

Prompt/answer: `PROMPT.md`, `ANSWER_raw.txt` (agy, gemini-4-neon-high,
effort high, mode plan; marker confirmed, 3 input sections, no code read —
implementation claims below classified accordingly).

## Accepted (design adopted)

- **Q1 Rank 1** target-span patching + clean-separation funnel over the
  88-row pool is the primary alignment method; Rank 2 harvest as
  baseline only; (d) rejected; (c) onset-only diagnostic. NOTE (own
  evidence): our tool already supports per-site `frame_range`; the
  missing piece is span determination from capture alignment +
  fail-closed onset checks. Implementation is new tooling → tests +
  PROVISIONAL until reviewed.
- **Q2 serial Stage 0 before any step-5 GPU**: extend EOS diagnose
  (PT, PV47), continuous eos_margin vs parent, factored §58 arms,
  DIAGNOSTIC_ONLY lock, hard gates/stopping unchanged.
- **Q3 Stage A first** (continuous AUC/FA/jitter + donor purity +
  encoder check), Stage B matched 2-arm only if Stage A confirms
  genuine gap. Gates recall ≥0.40 or Δrecall ≥+0.30 (CI-lo ≥+0.20),
  twin FA ≤0.15, AUC ≥0.75, ʕ|ħ retained.
- **Q4 hold**: no encoder_output/z_pre_eos sites yet; falsifiers
  (mismatched-donor, off-target, off-window) required for site claims.

## Measured this session (Stage A + trimming audit, CPU)

- **Q3-H1 (threshold/alignment-only) REJECTED**: generated q|k AUC
  0.525 (chance), paired Δscore +0.92 CI [−0.32,+2.18] ∋ 0
  (`q_audit.py` over probe-leg tokens; jitter ±frame variant not run).
- **Q3-H4 (donor dilution) REJECTED**: real donor [q] recall 1.000,
  AUC 1.0 (n=83 pos, stratified first-60-q-rows sample;
  `q_donor_purity.py`). Encoder q/k separation NOT audited (residual).
- ⇒ genuine generation gap: Stage B 2-arm block is the next q test,
  gated behind Q2 Stage 0 (caps mechanism), factored from dose.
- **Q2 trimming hypothesis FALSIFIED (reversed)**: donor trailing
  silence SHORTER than replay trim pool (STIT speech_bounds, n=300
  stride samples: median 0.13s vs 0.18s; p90 0.19s vs 1.03s;
  trail>1s 0.7% vs 10.0%; `trim_parity_audit.py`). Donor was trimmed
  at speech_end+0.15s by construction. Caps mechanism therefore not
  donor-untrimmed-endings; EOS diagnose (running) discriminates
  head-drift vs regime split.

## Rejected / deferred

- Q1(c) teacher-forced donor: deferred (onset diagnostic only).
- Q2 Stage-1 head-only fit before diagnose completes on PT/PV47:
  deferred until dumps land (PV11 running at write time).
- Q4 new site families: deferred per Neon (accepted).

## NOT verified

- Neon did not read code/tests (inline bundle had no source files);
  tool-capability statements (frame_range, span indices in capture
  npz alignment metadata) to re-verify against activation_capture /
  activation_patching sources before building Rank 1.
- Jitter (±1/2 frame) q-probe sensitivity; encoder q/k features.
- EOS diagnose verdicts (dumps in flight).
