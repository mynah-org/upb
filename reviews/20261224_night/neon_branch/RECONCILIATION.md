# Neon branch reconciliation (2026-12-25)

Source: ANSWER_RAW.txt (agy gemini-4-neon-high, marker confirmed, 5
files, 20,909-byte bundle). Verdict: FALSIFY I-a / HOLD I-c CLOSURE
FOR 0-GPU-h FORENSICS / PROCEED TO M3 NEXT / DESIGN-ONLY HOLD LAUNCH
FOR LEVEL-II (c).

## Adopted

- Split verdict accepted as corrected by the Rank-0 forensics:
  I-a falsified (linear+MLP, PT+DE, audio+text cells). I-c NOT
  falsified by BASE/deconfounded-MSE probes (no gradient pressure
  toward text-alignment features — Neon Q1.A.1, confirmed by direct
  classifier AUC 0.845/0.879 vs length baselines 0.509/0.453).
- AUC=0.29 anomaly explained by forensics: paired relative L12
  distance base-vs-textmismatch median 0.61 (h_t genuinely shifts;
  wordcount diff median −0.5 rules out length artifact); step tags
  benign (z 0..374 vs layers 1..374, terminal step retained);
  CFG batch-0 identity consistent (AUC ≠ 0.500 exactly where text
  changes). Early M1 receipt wording ("I-c falsified") corrected to
  the exact scope in M1_RECEIPT.md.
- eos_head check (Q5): no contradiction with §66 — TRUNC suppression
  preserved (paired terminal diff −0.32), TEXT_MISMATCH diff +0.05
  (no false firing), RATE_SLOW +0.40.
- Branch ranking adopted: Rank-0 forensics (done, 0 GPU-h) → M3
  soft-DP feasibility (~1–1.5 GPU-h, next GPU spend) → Level-II (c)
  design-only, launch gated on R_oracle (owner ratings A2 + ES
  oracle v2 still pending) + words[] QA + owner GO. M2 patching and
  narrow (b) closed. Variant (a) survives only as m-channel
  refinement: screen_a shows m_hat terminal AUC 0.95–0.99 on full
  mismatch but p_hat gates fail (advance 0.22–0.26 > 0.08; max p̂
  ~1.08 > 0.20) and suffix m AUC 0.71–0.72 — no serving use; next
  (a) step is free-running read-only evaluation, not deployment.
- STIT: keep tail_margin decoupled as truncation detector; internal
  omission leg needs a different span/floor solution — word-span
  re-screen (0.552/0.585) confirms floor, not span supply.

## Not adopted / deferred

- Level-II (c) launch: held per Neon conditions (R_oracle pending,
  owner GO for training change). Design criteria (piecewise warps,
  text-side perturbations, natural room-tone pauses, 3-arm matched
  control) recorded in PLAN §13.29 for the next window.
- M3 execution: next GPU spend queued for next window (needs M3
  capture/alignment code; tonight's remaining hours went to
  forensics + closeout). No GPU left unguarded: queue empty except
  HELD TRAINB.

Budget at review time: 217.396/380 COMPLETE (formal guard read
2026-12-25T01:0xZ on dgx1).
