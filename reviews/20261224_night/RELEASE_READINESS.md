# HF release readiness evaluation (2026-12-24, coordinator)

Decision input for owner (no publication without explicit owner GO;
nothing published by this evaluation).

## Current public state

- Public: G1.1 anchor generation (gallery label A0 EMA) on
  `gabrione/pocket-tts-upb` — best validated public model (MODEL_MATRIX
  #1). G0 Mixed23 line is historical (v0.1.0 tag), not resumed.
- No STABLE_RELEASE exists for current UPB-native line
  (MODEL_REGISTRY.md, 2026-12-12, still accurate).

## Candidate vs public (D3b@3000-R1 / D3a@3000 vs G1.1)

| axis | G1.1 public | D3 line (research) |
|---|---|---|
| languages | anchor 7 + de/es/pt | + ar (/q/ measured acquisition) |
| Arabic /q/ | not acquired | recall .446–.556 enlarged panel, ΔCI-lo > +.33 |
| retention | qualified 2-of-3 seeds (de/es/pt) | PT retention measured; context effect INCONCLUSIVE |
| EOS/completion | defects present, characterised | EOS_PATHOLOGY all doses; clean-EOS gate FAIL; promotion HALTED (§61-63) |
| caps | — | E4 form caps8 pooled 2.26% > 2.0% FAIL |
| serving/frontend | published route | same evaluator contract (generation_parity PASS tonight) |
| licence/repro | published | checkpoint + genealogy recorded (MODEL_MATRIX); frontend provenance per G1 notes |

## Verdict

NOT READY for a stable release. The Arabic line's promotion is blocked
by EOS gates (clean-EOS FAIL at every dose; caps8 FAIL on the E4 form),
not by phonetic acquisition. Publishing D3 as "stable" would overstate
completion/stopping behaviour. Options for owner:

1. Keep G1.1 as the public model; D3 stays research candidate
   (current state). Gallery labels it exactly so.
2. Research preview of D3 (clearly scoped: Arabic experimental, EOS
   limitations named on the card) — needs owner GO + card/manifest
   preparation (weights, frontend routes, checksums) as a separate
   reviewed step.
3. Unblock path (science): EOS mechanism work in flight tonight
   (M1 probe screen → branch-gated induction). Re-evaluate promotion
   only when clean-EOS + caps gates pass on a frozen candidate.

No files prepared for upload tonight; no HF action taken.
