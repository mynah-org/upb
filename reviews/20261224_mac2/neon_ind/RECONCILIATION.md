# Neon IND reconciliation — identification vs induction (2026-12-24)

Source: `ANSWER_RAW.txt` (agy gemini-4-neon-high, bundle 71,812 bytes,
marker confirmed, 5 files). Verdict: KEEP PROBE-FIRST (M1+M4) WITH
MANDATORY DECONFOUNDED PROBE SPLIT; frozen deconfounded head (a) first
induction step; HOLD (b)/(c) backbone adaptation until M1+M2+M4.

## Confirmed / adopted

- Four levels kept distinct: I-a explicit linear cursor (BASE-fit,
  zero-shot F1-F4), I-b causal participation (M2 patching), I-c readout
  induction on frozen h_t (DPI: a trained head cannot create information
  absent from h_t; it induces the extraction function, not the
  representation), II backbone adaptation under temporal supervision.
- M1 failure NEVER implies unlearnability (Level II untouched), never
  "absent from h_t" from a BASE-only probe (clock/progress collinearity,
  Duplex W214b/W247), never "TF EOS is a clock" (§66/D4 falsified;
  failure instead points to local terminal-match + acoustic-end
  detection), never "M3 cannot work" (M3 reads Mimi latents).
- Branch matrix adopted verbatim into INDUCTION_PREREG.md.
- Splice-seam shortcut: audio-spliced SUFFIX_SWAP can be solved by cut
  detection without reading text. Zero-splice TEXT_SUFFIX_SWAP /
  TEXT_MISMATCH / TEXT_EXTEND adopted as killer gates; audio splices
  require benign matched-splice controls. Pause inserts must use
  natural room-tone/Mimi-encoded silence, not digital zeros (W179
  energy floor ~peak-31 dB).
- 2-channel (progress, on-track) head parameterization adopted.
- Plan leakage: a frozen-backbone head reading h_t is an internal
  belief monitor, not a target-blind acoustic verifier; if free-run
  derails, the head likely agrees with the hallucination. Serving use
  blocked when p_hat > 0.85 at premature stops or M4 R_oracle < 0.30.
- (b) mitigations adopted: co-train flow-matching+EOS+replay (upper
  layers without flow loss misalign with frozen flow head), aux grad
  norm cap 5-10%, Arm 1 (drop head at export) before Arm 2 (zero-init
  gate), retention + speaking-rate-variance + listening gates.

## Corrected by us (Neon catch verified in code)

- `fps_accounting.py` nuclei check compared nuclei against
  margin+n_phones = frames - phone_repeats (neither frames nor the
  nucleus repeat count). Fixed and rerun (same inputs, STIT src
  mynah-stit): nuclei > frames = 0 rows in both subsets (the raw-count
  conclusion survives, now correctly computed); single-token nucleus
  CTC (2*nuclei-1 > frames) infeasible in 138/9925 (1.39%) and 3/192
  (1.56%). Continuous nucleus-weighted regression is unaffected;
  multi-class DP alternation avoids the single-class blank bottleneck.
- Worst-language phoneme infeasibility is worse than our summary
  stated: overall 6.22% (617/9925), but et.cv 36.1% and nl.fleurs
  38.9% subsets. Filtering infeasible rows would bias toward slow,
  clean speech and distort language balance — adopted: no infeasibility
  filtering; nucleus-weighted word-interval targets instead.

## Amendments made to BD_PREREG.md

- M1-DECONFOUNDED split mandatory before any "absent" conclusion.
- PRE-0 (0 GPU-h CPU head fit on M0 384-head cache) with stated limits.
- Never-conclude list added.

## Not adopted / deferred

- (b)/(c) costs and gating kept as Neon ranked them; (c) additionally
  requires owner GO per continuous-training promotion rules. No
  architecture implementation this window (design only, per owner).
