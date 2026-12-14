# Evidence levels for UPB research

UPB uses three deliberately different levels. An exploratory result is not
required to satisfy the publication or release contract; it must instead be
reproducible enough to decide what is worth confirming. A stronger level may
only be claimed when all requirements of that level are met.

## 1. Scientific exploration

Purpose: discover phenomena, localise mechanisms, rank hypotheses, and choose
cheap discriminating tests.

Minimum record: a reproducible script or command, input and output hashes,
the exact subset and exclusions, an explicit `EXPLORATORY` label, and the
limits of the instrument. Existing audio, checkpoints, representations and
acoustic readouts may be used. A small or one-seed panel is acceptable.

Allowed claims are directional patterns, localisation, and hypothesis
ranking. Exploration does not establish architecture superiority, causal
mechanisms, a promotion gate, a release capability, or a publication claim.
Listening observations are supplementary and are never substituted for a
calibrated measurement.

## 2. Confirmatory experiment

Purpose: test one preregistered hypothesis against matched controls.

Required: frozen decision rules and falsifiers; matched parent, recipe, seed
and panel where applicable; reviewed implementation; validated real-speech and
codec controls; paired common-sample results with missing-sample bounds;
target recall and twin/non-target false alarms; complete provenance; and
worker evidence on the final revision. A model or intervention claim normally
requires replication across at least two seeds or an explicitly justified
single-seed limitation.

Results may be `MEASURED`, `NEGATIVE` for the tested form, or `INCONCLUSIVE`.
Tool failure is recorded as an implementation or measurement failure, not as
a model failure.

## 3. Publishable or release-quality result

Purpose: support an external scientific claim or a UPB capability/promotion.

Required: a confirmed result plus independent review and at least two
independent anchors; held-out slow and fast cells; cross-language and
cross-speaker coverage; calibrated acoustic and recognition instruments;
paired intervals and missing bounds; blinded listening when listening is part
of the claim; deterministic dataset receipts; and complete versioned
provenance. Release claims additionally require the applicable model and
capability gates.

These levels are cumulative for the claim being made, not for every useful
action. The current ZS1 and dose work is explicitly exploratory unless its
registered confirmatory rules are satisfied. Validation work can proceed in
parallel without forcing every inexpensive exploratory probe to carry the
full publication contract.
