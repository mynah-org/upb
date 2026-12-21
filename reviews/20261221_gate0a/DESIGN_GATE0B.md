# Gate-0b — TRIM25P pool rerun of Gate-0a (pre-registered 2026-12-21 night)

Identical cells/readout/decision rules to `DESIGN.md`; only the pool
changes: checkpoint SEQSTEP3TRIM25P-S23 @500 (dgx2), same 15-pair PT
nasal panel. Rationale: Gate-0a on PTACQ was INCONCLUSIVE (instrument):
clean host baseline already nasal-side on the frozen probe. In SS57 the
TRIM25P pool (dgx) showed interpretable continuous creation deltas
(+7.7..+10.1 on pair ...000005) under legacy decode-step patching, so
the anchored-prefill A1 test discriminates there. Builder
`build_gate0b.py` differs from `build_gate0a.py` only in checkpoint,
staging/output paths and ids (diff-auditable). Readout:
`readout_gate0a.py` with CAPTURE_DIR/SWEEP_ROOT pointed at Gate-0b dirs
(glob PTPREFILL-GATE0B-* requires the adapter tag glob updated at run
time; see GATE0B_RECEIPT when run).
