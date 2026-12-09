# PREREG B30U-S - B30U recipe started from sum11 (EXPLORATORY; written 2026-12-05 05:27 UTC per worker `date -u`, before
training; coordinator directive after DEVX)

EXPLORATORY by construction: the choice of start (sum11 instead of c1_75) was made AFTER seeing the DEVX estimates, which
showed that, with Kabyle power, the full additive merge sum11 stays within about -.10 of KC on q|k and ðˤ|ð while c1_75 (the
recorded strongest-merged rule result, kept unchanged) costs Kabyle clearly (q|k -.245, ðˤ|ð -.154 vs KC). A start chosen
on the evaluation panel cannot support a confirmatory claim; estimates only, no recorded verdict changes, hold untouched.
- Start: preserved sum11 delta (76faf5a6, = historical C-MERGE), scratch base Mixed23 + sum11. Plan: weekend/shared/joint_b30u
  unchanged (sha 789d2707; lost-cell carriers upweighted, q|k carriers kept, replay identical to B30M), train_r1_twin.py KC
  recipe, 600 steps, seeds 20261201 (b30us) and 20261202 (b30us2); export vs Mixed23 with numeric parity; 12-clip bitwise tie.
- Renders: dev (seed 11) + stress (11/12) + DEVX Kabyle panel (613 utterances, seed 11), same generator / settings.
- Primary readout: paired vs sum11 - Kabyle q|k, ðˤ|ð, zˤ|z on DEVX (powered); Tamil ɻ|r, ɭ|l on dev (underpowered:
  direction only). Secondary: vs KC on DEVX; vs B30U (b30u / b30u2, c1_75 start) on DEVX and dev; seed 2 - seed 1. Stress
  clip triage as usual. No PASS / FAIL assigned.
- Cap: 75 GPU-min for both seeds (37 booked each; seed 2 is skipped if seed 1 overruns). Then the GPU stays idle to 11:00.
