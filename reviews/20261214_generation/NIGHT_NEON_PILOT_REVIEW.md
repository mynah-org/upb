# Neon High review — overnight geodesic pilot

The exact prompt is `NIGHT_NEON_PILOT_PROMPT.md`; this is the captured
independent answer, sanitized to repository-relative references.

## Verdict

**HOLD / REPLACE.** Do not launch the proposed pilot as written.

Blocking reasons:

1. W2-HYBRID and W2-HYBRID-P2 are seven-language parent anchors, not the
   acquired PX/PY emphatic checkpoints. Their modifier lane is effectively
   untrained for the proposed Kabyle/emphatic question, so their +u/-u
   difference cannot test learned entanglement.
2. A random vector in ambient post-encoder R^1024 mostly leaves the column
   space of `out_proj` and under-perturbs the backbone. The post-context patch
   also suppresses context-block propagation to neighbouring vowel tokens.
3. Two diffusion seeds do not replace the required training-seed comparison,
   and the pilot omitted the in-subspace trained-feature control and trained
   host controls (`ðˤ`, `tˤ`).
4. The calibrated identity/twin-false-alarm readout is still missing, so new
   audio would remain `PROVISIONAL_ACOUSTIC_ONLY`.

## Required replacement

First complete CPU-only work: (a) paired contract-valid ZS1 readout on the
already verified audio; (b) context-aware geometry and projection sensitivity
on PXZS1–4/PYZS1–2 against W2 negative controls; (c) existing PXZS2–4 audio
checks for trained-host controls and recovery of PXZS1 artifacts. Only after
those pass should a geodesic launcher be preregistered and reviewed.

The later geodesic design must use the pre-context site as primary, actual
scale-specific angles rather than linearly scaled angles, static plain-phone
subspaces, in-subspace and `out_proj`-column-space controls, trained hosts,
private RNG, null parity, locality, M000 alignment, and missing-sample bounds.

## Interpretation rule supplied by Neon

- Symmetric erosion across +u, -u and in/out-subspace controls supports
  geometry/base dilution only if the untrained control shows the same effect.
- Directional +u erosion, opposite-vowel behavior, trained-seed spread and
  trained-host calibration support learned entanglement only after the control
  geometry and codec/identity gates pass.
- Intermediate asymmetry plus symmetric erosion is synergy, not proof of one
  cause.
- Parity/locality/alignment failures or an uncalibrated codec readout make the
  result INCONCLUSIVE, never a model failure.

## What remains unverified

The live worker state, PX/PY checkpoint availability and CPU geometry were not
part of this design review. No GPU work was authorized by this review.

NEON_PILOT_REVIEW_END
