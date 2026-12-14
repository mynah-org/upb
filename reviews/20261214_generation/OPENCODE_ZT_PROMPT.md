# Read-only implementation and evidence review

Do not modify files, run shell commands, or launch jobs. Read the actual source and tests in this exported UPB
workspace, especially:

- `experiments/r9/next/intervene.py`
- `tests/test_intervene_spec.py`
- `tests/test_intervene_torch.py`
- `FINDINGS.md` around the existing plain-z sufficiency result
- `reviews/20261214_generation/NIGHT_NEON_PILOT_REVIEW.md`
- `reviews/20261214_generation/RESULTS.md`

Assess two separate questions, most severe first, with file:line and class CONFIRMED DEFECT / GAP / NOTE:

1. Does the intervention launcher fail closed and preserve the declared contract for a feature injection on plain z,
   including arm/schema checks, token selection, interaction_scale=0, output separation from standard readouts,
   source/provenance recording, locality/parity controls, and refusal of malformed specifications?
2. The existing exploratory ZT artifact reports 111 plain-z tokens: marked rate 0.036 for null, 0.486 after injecting
   `mod_pharyngealized`, 0.477 with the interaction term disabled; s plain-twin false alarm is 0.031 and q plain-twin
   rate is 0.0. Does this support only the narrow claim that the modifier lane is sufficient to trigger the calibrated
   marking probe on this checkpoint/panel? List exactly what it cannot establish (identity, base preservation,
   cross-seed/parent generality, current paired/twin validity, audio mechanism, or publication-level evidence).

End with: MUST FIX BEFORE REUSING, SAFE AS EXPLORATORY, and what you could NOT assess.
