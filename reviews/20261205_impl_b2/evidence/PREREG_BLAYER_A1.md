# PREREG_BLAYER Amendment A1 (scheduling only; written before any LS / NMS output exists)

- Reason: coordinator directive at admission (keep the GPU busy after G2P-CROSS). The CPU measurement started at
  07:39 UTC needs ~2.3 h (about 108 s per weight variant); on the GPU the same script needs a few minutes.
- Change: the interference measurement runs as the GPU job W2-BLAYER-INTERF (same script, same data draw, same rule,
  `--device cuda`, output `blayer/interference_gpu/`). **The GPU run is authoritative** for the selection; the LS / NMS
  deltas are built from its SELECTION.json in the same job (CPU step, `wk2_build_ls.py`, audited).
- The CPU run (`blayer/interference/`) continues to completion as a numerical cross-check only (CPU vs GPU float
  differences); if its selection differs from the GPU selection, both are reported and the GPU selection stands.
- Nothing else changes: data, operations, eligibility rule, k ≤ 6, greedy combined check, NMS definition, panels,
  evaluators, decision rule, budget cap (GPU booked 12 for the measurement + 30 for the panel evaluation; item cap 65).
