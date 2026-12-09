# PREREG B30-REP - second-seed replication (owner budget order (c); written 2026-12-05 ~01:57 UTC before any B30 / B30M
dev decision was read)

Arm: the B30 / B30M arm whose dev decision is PASS or PASS_PENDING_LISTEN (PASS first, then best worst-cell lower 95
delta d, then lower net harm); if none, the closest arm by the same key. Everything identical to that arm (plan, init,
recipe, 600 steps, checkpoints 300 / 600) except the trainer seed 20261202 (batch order, LoRA init, CFG dropout draws).
Evaluation: B25 dev panel seed 11 + stress seeds 11/12, same generator; 12-clip control tie; combined with the B30M
combined dev set. Readout: frozen cmerge_readout vs the specialists (same dev rule) and paired rep - original arm per cell.
Replication reading: a dev conclusion replicates when the rep arm reaches the same per-cell verdicts; per-cell rep -
original intervals are reported as seed variability (no new selection, never a held-out claim). Runs only if the cap
allows (NEED 40) and before the 11:00 UTC hard stop.
