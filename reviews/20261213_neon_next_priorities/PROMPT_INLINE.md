# Independent Neon High review: next UPB scientific priorities

You are the independent scientific co-reviewer for UPB. Use high effort. This is a read-only decision review: do not
launch experiments, modify files, or give a generic summary.

## Binding objective

UPB seeks one compact shared phonetic backbone that can acquire phonetic capabilities from real speech, retain them,
compose phonetic identities and modifiers including combinations never trained, and reuse them across languages and
speakers, with no inference-time modules and no per-language models. Pocket TTS is the experimental foundation, not the
scientific boundary. Track S (supervised model evolution) and Track C (compositionality/mechanisms) are judged apart.

## Current verified state

- The latest handover readouts are in `reviews/20261214_readouts/`.
- C1-F and C1 extensions are NOT READABLE under their registered baselines; an exploratory flat-vs-hybrid direction is
  suggestive but not an architecture verdict. A flat parent failed the required plain-s gate and a separate flat
  baseline/source contract was invalid.
- R1 is a literal FAIL on the registered Swahili improvement clause: whole-pool changes versus capped-pool are about
  -0.039 [-0.101,+0.023] and -0.048 [-0.105,+0.009], so the required >=0.025 improvement is not demonstrated. Against
  the anchor, the retention costs remain about +0.0465 and +0.0354. Acquisition/twin and other-language conditions
  were met. Do not claim pool size and shares were separated.
- ZS1 is INCONCLUSIVE: all three generation entries failed an evaluator source-contract check before producing audio;
  no scientific zero-shot rates exist.
- The first measures run is not generally authoritative. `reviews/20261214_measures/EVALUATION.md` says M1 gives an
  exploratory q codec ceiling, no zˤ ceiling, and an invalid sˤ probe on real speech; M2's initial branch is rejected
  and M2b is owed. Every measure needs its validity gates.
- The replay line is frozen. No new training is queued. Both GPUs are idle. Training requires a pre-registration,
  independent review and owner GO.

## Candidate agenda already in the repository

`PLAN.md` sections 13.4, 13.9, 13.12-13.16 and `STATE.md` sections “CURRENT SCIENTIFIC POSITION” and “RESEARCH AGENDA”
propose, in broad order: repair/validate instruments and codec effects; compute the transferability score T and read
ZS1 with exact/nearest-neighbour/other/deleted outcomes; finish the C1 calibrations and controls; run the equal-angle
geodesic test to separate backbone entanglement from input geometry; test fast-segment realisation; then, only if the
stage-1 evidence selects it, consider the I9 effect-consistency objective with the I9-bal balanced-host control.
The first training proposal is approximately four GPU-hours and still needs scientific review and owner GO.

## Questions

1. Reconstruct the strongest current scientific diagnosis, separating VERIFIED, EXPLORATORY, INCONCLUSIVE and HYPOTHESIS.
2. Rank the next three priorities by information gain and scientific necessity, not convenience. Say which are CPU-only,
   generation-only, or training; identify the exact control and falsification rule for each.
3. Decide whether ZS1 scoring, C1 calibration/geodesic tests, M2b/codec validation, or the I9/I9-bal proposal should go
   first, and why. Do not treat an invalid instrument or a failed source contract as a model result.
4. Identify any tempting but unjustified action that should be refused now.

End with a compact recommendation for the main agent. Confirm that this review is based on the evidence above and is
not an authorization to train or queue work.
