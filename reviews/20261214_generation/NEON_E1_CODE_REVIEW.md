# Neon High review of E1 script — 2026-12-14

**Decision: REVISE before execution.** Neon read the actual
`explore_dose_timing.py` source and cross-checked the existing dose export
contract. It found three correctness issues, all fixed before the worker run:

1. The local peak had been selected only on M150 and compared with an
   unmaximised M000 centre. The script now performs the same peak search on
   both arms and compares `target_at_peak` with `m000_at_peak`.
2. Missing M150 token centres had dropped all other measurements. The script
   now keeps M000-centred and symmetric-peak measurements when the own centre
   is missing, reports `attempted` and per-group failures, and makes the own
   centre optional.
3. File/role and token-symbol pairing had not been asserted, and the control
   strata ignored non-zˤ emphatics. The script now checks pairing and splits
   `before_zˤ`, `after_zˤ`, `other_emphatic` and `none` using the file phone
   sequence.

Neon also recommended exact 10-ms offsets, signed drift, an empty-input guard,
and atomic publication; these were applied. Neon did not inspect worker audio,
so this remains a static code review and the resulting readout remains
`EXPLORATORY` acoustic evidence only.
