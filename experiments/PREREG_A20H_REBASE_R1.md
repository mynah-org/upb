# A20H rebase R1 — current-source matched readout

Status: preregistered after the A20H artifact-contract diagnosis, before the
repaired generation, 2026-12-05.

## Diagnosis

The original A20H evaluation wrapper first failed because literal `RUN:` tokens
were passed where `a20h_eval.sh` required concrete run directories. After that
contract was repaired, the legacy factorized parity was `0/3`. The historical
A20 WAVs were generated with the original Neon encoder source
`b8158558bb6c77199a7a51f4a2568ceb2175bd87dec92f4973a9b30734236dc8`; the
current fixed encoder is `925ce3e1ea8fa3f12a9bc6173af83446db359ef3d29fffaa9e451467cfe02131`
and explicitly passes `feature_version` into feature construction. The serving
bridge itself is unchanged at `2dd0c5880d22df4f510288cf273abc378a4da98d56a4df559d68948d35ad9c23`.
The mismatch is therefore a source-version compatibility issue, not a bad
checkpoint. The old 0/3 result remains immutable evidence.

## Fixed rebase procedure

- Do not retrain either A20H checkpoint.
- Run the patched evaluator with
  `A20H_ALLOW_LEGACY_PARITY_DRIFT=1`.
- Preserve the historical parity as `legacy_parity_drift` in the output.
- Generate the current-source `held+fac` factorized control, `held+hyb`
  hybrid arm and `held+hybp` permuted control in the same process, with the
  unchanged 297-item panel, same prompts, seeds 11/12 and 2,376 expected
  clips. The current-source `held+fac` is the matched control for the new
  arms; the historical A20 WAV is not silently substituted.
- Require complete coverage, current-source parity metadata, no caps or
  missing records, and the existing calibrated/limited acoustic readout gates.

The result can qualify the A20H comparison only as far as its existing
calibrated Kabyle evaluator and EOS/duration controls permit. It cannot turn a
representation or teacher-forced loss signal into an acoustic win by itself.

