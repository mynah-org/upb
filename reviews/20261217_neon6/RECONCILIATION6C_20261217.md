# Neon #6c reconciliation (2026-12-17)

Source: `NEON_RAW6C_20261217.txt` (15,778 B). Verdict: **BLOCKED** — narrow
surgical pass required before SHIP-EXPERIMENTAL-OK. All B1–B7 PARTIAL.
Blocking items: (1) inconclusive-candidate must not bypass uncovered hard
failures; (2) SKIPPED_ALLOW_UNJUDGED must not grant PASS via
any_path_improvement; (3) choose_shift max_unjudged_share alignment +
McNemar requirement for premature-pathological gain; (4) filename=None
cluster key, unrounded delta_good, n=79→80 CP non-monotonicity,
closed-scope subset validation; (5) §30/docstring four contradictions.

Disposition: fix pass delegated to tool subagent (same session). Tool
remains deployed at sha 1705b82a… on both workers labelled Experimental;
the coordinator's manually-derived D1 checkpoints (B3500-D1REFIT2,
PT50-D1REFIT, DE50-D1REFIT, T3C2-D1REFIT) are unaffected (they predate /
bypass the tool's export gate and carry their own derivation proofs).
Free-running confirmation of the tool-exported candidate (export_smoke2):
PV caps 0, FR Δ+0.0035 — identical to coordinator fit2 (same head).

Status until surgical pass lands: tool BLOCKED for promotion; usable as
diagnose/fit research script with coordinator gate review per run.
