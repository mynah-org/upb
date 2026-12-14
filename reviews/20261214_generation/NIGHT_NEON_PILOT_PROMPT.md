# Neon High — overnight geodesic pilot design review

Act as an independent ML/scientific co-investigator, not as an approval
rubber stamp. This is a read-only design review before any new generation.
Do not assume that a successful tool run is a model result.

## Objective

UPB is testing whether high-strength phonetic modifiers lose the plain
consonant because of (a) joint encoder geometry/base dilution, (b) a learned
backbone readout that is entangled with the trained emphatic hosts, or (c) a
codec/acoustic mechanism. No training is allowed in this work order.

The inherited Round-3 design calls for equal-radius spherical arcs from the
plain `z` encoder output: +u (the marked/emphatic tangent), -u, and random
orthogonal dummy directions, with the same base projection and angle at each
strength. It asks for sibilance, signed asymmetry, decode rates, and seed
variance. The inherited full design is larger than is sensible for the night
budget; a small, explicitly exploratory pilot may be proposed, but it must
not be silently promoted to the full preregistered verdict.

## Evidence already measured tonight (CPU-only, current W2 anchors)

On one-segment, null-language encoder geometry, the current source hash equals
the source hash recorded by W2 checkpoints. For W2-HYBRID and W2-HYBRID-P2,
the `mod_pharyngealized` lane is 5.29 and 5.51 respectively; the interaction
difference is only 0.048–0.072, so lane/interaction ratios are 76–113. The
front-normalized cosine for `z|zˤ` is about 0.46–0.50 (EMA) and the
one-segment encoder-output cosine at strength 1.25 is about 0.63 (HYBRID EMA)
and 0.64 (P2 EMA); raw values are about 0.67 and 0.71. Other hosts vary,
especially `t|tˤ` on P2. These are encoder-geometry measurements, not audio
measurements.

The prior verified ZS1 generation has three 8k EMA parents (hybrid H, hybrid
P2, flat), a matched 464-row/23-language panel, seeds 11 and 29. Its free CTC
readout is exploratory only: no target/twin false alarms, paired intervals,
or C-core verdict. Neon previously required a contract-valid paired readout
before architecture conclusions.

The existing `intervene.py` launcher supports front operations and output-site
slerp toward a substituted segment, but it does *not* implement the exact
equal-radius +u/-u/orthogonal-vector arcs. It must not be used as if it did.

## Proposed overnight pilot (please critique or replace)

Implement a separate, clearly named exploratory launcher that patches the
encoder output entering the Pocket-TTS backbone, after computing the ordinary
plain and marked encoder outputs for the same text. For each selected marked
token and alpha in {1.0, 1.25}:

1. let `e0` be the plain-token output and `e1` the marked-token output;
2. compute the angle from their normalized vectors and use a common radius;
3. generate +u (the tangent from e0 to e1), -u, and two deterministic random
   directions orthogonal to e0 and +u; document exactly how any broader
   base-feature subspace is estimated;
4. preserve all other token outputs and all prompt/noise/seed settings;
5. run only a small matched panel containing the same target-bearing prompts
   on W2-HYBRID and W2-HYBRID-P2, two generation seeds, and the same EMA
   weights. Keep outputs in a fresh audit directory. Budget estimate must be
   explicit and below the 10 GPU-hour overnight ceiling.

The pilot would read acoustic sibilance and the existing calibrated proxies,
but it would be PROVISIONAL unless the launcher receives independent review,
has parity/locality tests, records every vector norm/cosine/projection, and
has complete generation manifests. It must not claim target identity from
acoustic shift alone.

## Questions

1. Is this pilot scientifically discriminating given the evidence above, or
   is another CPU-only control higher value?
2. What exact invariants and negative controls are mandatory for the launcher
   to avoid the same failures as the rejected ZS1 evaluators?
3. Is the proposed construction genuinely equal-radius and equal-base-
   projection? How should the base-feature subspace and random vectors be
   defined without leaking the marked output or changing context?
4. What result patterns would support geometry, learned entanglement, synergy,
   or simply an instrument/codec failure? Give a decision table that does not
   overclaim.
5. Given the current evidence and the no-training constraint, what should be
   the next authorized action tonight?

End your answer with the exact marker `NEON_PILOT_REVIEW_END`.
