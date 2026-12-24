# Neon High consultation 1 — STIT completeness scorer redesign (2026-12-24)

Independent scientific review, read-only. First line of your reply MUST
confirm the END OF INPUT marker and number of files read. Separate
MEASURED facts from HYPOTHESES. End with a verdict. Do not propose
editing files or granting approvals.

## Measured situation

STIT `ctc_tail.verify` p_complete (prefix-end posterior) failed an ES
battery v4 (receipt included): recall/truncation/wrong-final/zero/
controls pass, but INTERNAL_OMIT false-complete 0.90-0.98, APPEND+
REPEAT 0.91-0.96, DROP_LAST>=160ms 0.24-0.50. Diagnosis: prefix-end
posterior is structurally blind to internal omissions and appended
content. ES recognizer itself is competent (PER 0.122 on real speech).

A prototype (`coverage_scores.py`, included) derives additional
measures from the SAME CTC logp matrix, no new recognizer:
forward-backward token occupancy, terminal mass, tail residual
(free-path gain after Viterbi completion), windowed fit deficit,
end-posterior entropy. Forward-backward verified exactly against an
independent brute-force DP; synthetic planted-defect tests pass
(omission -> middle occupancy collapse; append -> tail residual;
stretch/silence metamorphic invariants hold). All evidence so far is
synthetic; no real-audio calibration yet.

## Questions

1. Are these measures sufficient in principle to close the three
   failure modes (internal omission, append/repeat, salient final
   drop)? Which failure modes remain structurally invisible to ANY
   function of (logp, targets) without a language model or duration
   model? Be precise about identifiability limits.
2. Occupancy-based omission detection: confounders (coarticulation,
   repeated phones, skip transitions absorbing omissions, recognizer
   peakiness vs occupancy spread)? How should occupancy be normalized
   (per-token expected duration prior?) to avoid duration-model
   smuggling?
3. Tail residual: false-positive sources (natural trailing breath/
   mouth noise, recognizer blank posterior miscalibration, codec
   tails)? How to calibrate abstention?
4. Aggregation discipline: recommend a minimal, interpretable
   combination rule (conjunctive gates? logistic on standardized
   measures?) that keeps each measure separately falsifiable, and a
   battery design (defect legs + calibration split discipline) that
   would convince a skeptic. What sample sizes per tier?
5. API placement: new experimental module vs extending ctc_tail
   without breaking existing semantics? What invariants/tests must a
   STIT implementation carry (metamorphic relations exact vs
   tolerance-based)?
6. What NOT to build: simpler alternatives we may be overengineering
   past, and failure modes of this whole family (e.g. recognizer
   posterior quality ceiling).
7. Prioritized roadmap: synthetic -> real-audio screen (existing
   battery outputs can be rescored from saved logp? note: our
   batteries saved scores, not logp) -> calibration -> lock. Costs.

Files follow. END OF INPUT is the last line.
