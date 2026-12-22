# H1 T01 train receipt (2026-12-22 night, dgx1)

Entry `SA-E1-DGX-H1T01-23-TRAIN`: queue status INCONCLUSIVE /
TECHNICAL_FAILURE taxonomy with `artifact_state INCOMPLETE` — this is
an expect-stage artifact of my entry generation, NOT a train failure:
the ckpts stage declared `count: 1` but the run saved 2 checkpoints
(500, 1000); verify_artifacts reports `stage ckpts: 2 / expected 1`.
Producer stage ok=true. Direct verification from artifacts:

- `results.json` status COMPLETE, steps 1000, elapsed 1083.9 s,
  parent PAR23 = `SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt`
  sha256 `e22565b791f9884b…` (matches the D3a parent exactly).
- Checkpoints: `@500` sha256 `8c2873f06dd863b1…`,
  `@1000` sha256 `b85e46aba78c8e48…` (full hashes in worker
  `exp/nc1/H1T01-S23/train/`).
- donor_dev total loss 0.4043 (step 0) → 0.3692 (step 1000);
  donor_dev eos 0.0185 → 0.0077.
- Arm definition per sec.67 as amended: replay = sb-trimmed build
  (`H1PHASE0/trimmed/replay_h1.jsonl`, deterministic two-build),
  donor = verbatim R1, parent PAR23, seed 23, donor share 0.25,
  constant LR, joint scope — D3a recipe at 1000 steps.

EOS readout vs D3a@1000 (sec.67 endpoints) follows from the EOS dump
entries (retried after the mkdir/out-exists entry bug; see
Q2_READOUT_RECEIPT incident notes). Retention duals and AR /q/ recall
guards are computed only if the EOS decision is positive.
