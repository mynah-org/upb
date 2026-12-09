# B10 (prompt x guidance x F screen) -> B10F, recorded 2026-12-04 ~21:45 UTC before any B10 GPU use

Status: B10 INCONCLUSIVE (harness unavailable) -> B10F per DGX2_PLAN_REVISED.md ("INCONCLUSIVE or a failed combined
harness uses stock joint-2/F-off for the shared comparison, with saved exact ER-F as a Tamil-only positive control").

Why: the B10 grid needs (a) the documented speech-window + safe-gain pause-aware prompt path and (b) the A9 joint guidance
schedule (cfg 2 for four frames then 3). Neither exists as a validated generator path on worker B: A9 and its policy code
ran on worker A; worker B has only the stock serving path (u7_gen / generate_acquisition) and the EOS floor (er_gen /
MinEOS). Porting and validating a combined harness (two-key full-EOS no-op smoke, frame-agreement checks) inside the B10
window would not leave a verified harness; a half-validated grid would not support the B10 PASS rule.
What runs instead (B10F, no extra GPU slot): stock joint-2 / F-off for every shared comparison (B25 / B30 / B40); the
six-frame floor F as anchors on the named stress keys (B11+F, base+F, seeds 11/12) inside the B25 generation (wk_gen.py
WK_FLOOR, CPU-smoked); archived ER-F (dgx2b ER-F-ta-eval-20261204T123737Z, harness VALID) kept as the Tamil-only positive
control. The policy effect stays pending; the 50 reserved GPU-min go to complete shared-backbone pairs (B30/B40) per spec.
