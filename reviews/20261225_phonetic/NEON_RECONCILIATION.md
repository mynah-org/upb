# Georgian ejective screen — Neon High reconciliation (2026-12-25 night)

Independent review: `neon/PROMPT.md` + `neon/ANSWER_raw.txt` (gemini-4-neon-high,
marker-confirmed, 3 files). Verdict: **HOLD — DO NOT QUEUE TRAINING**.

## Measured tonight (coordinator-verified on dgx1)

- FLEURS `ka_ge` rev `70bb2e84...` downloaded; census 16,519 ejective tokens /
  2,879 rows (tʼ 5753, kʼ 2842, pʼ 2652, tsʼ 2645, qʼ 2253, tʃʼ 374);
  2,718 rows with ejectives in 1–20 s; donor slice 1,500 rows / 16,784 s
  (`KA-GATE/receipt_v1.json`, id-hash holdout).
- Pinned recognizer `wav2vec2-xlsr-53-espeak-cv-ft@2c733782da...`: vocab has
  NO ejective tokens; `representable()` FAILS for all six ejective phones;
  strict PER measurable rows = 0/100.
- Collapse-PER (ejectives mapped to plain twins, labelled diagnostic):
  **0.583** on eval100 (`KA-GATE/floor_v1.json`). Even ignoring the laryngeal
  mark, the pinned recognizer hears Georgian poorly.

## Disposition per Neon finding

| # | Finding | Disposition |
|---|---|---|
| Q1 aspiration shortcut | CONFIRMED (phonology): plain series is aspirated [pʰ tʰ kʰ]; SELECTION §1 corrected. Hull unaspirated [p t k] hard-negative control mandatory for any probe. | Accepted; probe design amended below |
| Q1 codec-latent probe alone | CONFIRMED risk (80 ms aliasing + generator circularity). Primary measurer must be decoded-audio tier; codec round-trip tier blocking. | Accepted |
| Q2 collapse-PER > .40 | 0.583 measured. Under prereg §9.1 as written: **STOP recorded**. This is recognizer inadequacy, NOT falsification of ejective learnability (H1/H2/H3 untouched). | STOP recorded; no gate weakened |
| Q2 re-rank Amharic vs Georgian | ACCEPTED as open decision: for a recognizer-independent screen, Amharic snapwre (493 verified speaker-disjoint speakers, floor .483 INVALID for PER leg) may dominate FLEURS ka (no speaker_id). Re-ranking required before any new screen preregistration. | Open; needs owner-visible decision note (no GPU tonight) |
| Q3 D3a parent + qʼ coupling | CONFIRMED: 2,253 qʼ tokens in donor threaten AR q retention and leak dorsal ejection into H3 kʼ holdout. Any future screen must exclude qʼ from H3 donor or stratify, and monitor AR q|k FA. | Accepted; prereg amendment required |
| Q3 slice/pass contradiction | CONFIRMED: built slice 1,500 rows vs draft assumption ~500; passes @1000 ≈0.67–1.33 at batch 4–8. Exposure math must be recomputed and frozen. | Accepted |
| Q3 FS0-analog unmatched | CONFIRMED: control must run to 1,000 steps (same saves). | Accepted |
| Q4 speaker audit | CONFIRMED: id-hash splits sentences, not speakers. Required: official split boundaries + SV-embedding clustering audit with τ_loose quarantine + τ_strict prompt pairing; claim ceiling PROVISIONAL until passed. | Accepted; CPU work, not yet run |
| Q5 measurer ranking | ACCEPTED: (1) direct acoustic battery corroboration, (2) peak-window auxiliary only, (3) codec-latent diagnostic only. Composite primary: frozen 50 Hz mid-layer SSL linear probe, real + codec round-trip tiers. | Accepted as design direction |
| Q6 §9.2 bar weakened | CONFIRMED: restore identity_calib bars (AUC ≥.90 point / BA ≥.85) or downgrade claim ceiling explicitly. | Accepted |
| Q6 ATLAS grading nits | Noted; ATLAS.md untouched tonight (subagent artifact; corrections listed for next atlas revision). | Deferred, recorded |

## Decision tonight

**Georgian ejective training screen: NOT QUEUED.** §9.1 STOP recorded
(collapse-PER 0.583 > .40; strict floor unmeasurable). No GPU-h spent.
Next steps are CPU-only and require a re-preregistration decision:
(a) recognizer upgrade/repair for ka/ejectives, or (b) recognizer-independent
local-contrast screen with re-ranked candidate (Amharic vs Georgian).
Either path needs: SV speaker audit, receipted IPA route (letter route is
NOT MIT-frontend output; §9.3 still blocking), aspiration-safe probe
validation with codec round-trip tier, qʼ accounting, frozen exposure math,
FS0-analog to 1000 steps.

What was NOT verified: confusion-matrix audit of the 0.583 (mapping vs
acoustic blindness split); SV audit; codec round-trip tier; any probe.
Hypothesis H1 (ejectives learnable by plain supervision) remains
UNTESTED, not falsified.
