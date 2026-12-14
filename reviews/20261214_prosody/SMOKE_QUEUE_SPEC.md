# Prosody worker smoke specification

This is the bounded implementation smoke inside the owner's 10.7 GPU-h
Track-A/Track-B authorization. It is not a scientific result and does not
authorize the 8,000-step pair by itself.

- Code export: commit `993cf6509da5281b7992b51f1be08de2d114a883`.
- Train/dev manifests: attached `a0` and `a1` files from the exact G1 pool;
  they are byte-identical across arms and receipt schema is `/3`.
- `A0-smoke`: `hybrid_v3`, `boundary_mode=none`, `phonetic_word_boundaries=true`,
  10 steps, seed `20261214`, on `dgx`.
- `A1-smoke`: same recipe and seed, `boundary_mode=typed`, on `dgx2`.
- Each smoke has a 0.05 GPU-h guard estimate and writes a result plus a
  step-10 checkpoint in a new runtime directory.
- After A1 smoke, run the exact pinned `standalone/run_generate.sh` path with
  evaluator and `upbn` both at the smoke export HEAD, on a seven-language dev
  panel with boundary metadata. The readout must show typed contract PASS and
  generation parity with `events_in_panel > 0` before any full training.

Required pre-full-training evidence: both smoke results PASS, checkpoint
config/receipt hashes match, typed known-drop count is zero, the A1 readout
passes its contract, and both DGX queue/budget/disk checks remain green.
