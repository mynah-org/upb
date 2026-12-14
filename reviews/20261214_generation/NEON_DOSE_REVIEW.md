# Neon High review — dose readout contract

## Initial verdict: HOLD; final review READY after fixes

The schema repair from the historical `id_zx.jsonl` contract to the current
`gen_zx_tokens.jsonl` contract is correct, and missing `decode_symbol` must not
be interpreted as a model failure. The corrected single-seed numbers are still
not contract-valid for a scientific conclusion.

### Defects that block a claim

- The real calibration has voicing and sibilance transposed between its means
  and reported differences. The real-target comparison is therefore invalid
  until the columns are repaired and asserted against each other.
- The registered rule requires every strength to use the strength-0 (`M000`)
  alignment. The current read used each arm's own alignment, confounding the
  high-strength cliff with alignment drift.
- The table omits strength 1.0 and absolute strength-0 levels, so it cannot
  test the registered joint operating point.
- It has no calibrated base identity, twin false-alarm, or trained-host
  controls. Acoustic band shares alone do not establish preservation of `z`.
- It is one hybrid seed (`PXZS2`), not the four-seed block, and the real
  comparison is unpaired raw speech without codec round-trip calibration.

### Evidence classification

- **MEASURED:** the historical evaluator script has an input-schema mismatch;
  the current token export has no `decode_symbol` field. These are instrument
  findings, not model failures.
- **EXPLORATORY:** on `PXZS2`, lower strengths show a graded vowel-side shift
  with near-zero voicing/sibilance deltas; higher strengths show vowel
  saturation with a large consonant shift and sibilance collapse. This remains
  subject to the alignment confound.
- **INCONCLUSIVE:** joint feature realisation and base preservation, the true
  cliff size, segment identity, twin/trained-host specificity, codec-calibrated
  bounds, and the salience/interface hypothesis.

### Required repair

1. Repair and assert the real-calibration column order and use identical FFT,
   bands and windows for real and generated audio.
2. Extract all strengths `{0, .5, .75, 1, 1.25, 1.5}` from the `M000`
   timestamps, and report attempted/scored/capped coverage plus an arm-own
   sensitivity table.
3. Recover all available `PXZS1–4` arms and include absolute baselines and
   paired bootstrap intervals.
4. Add calibrated identity, plain twins and trained-host controls before any
   joint preservation claim.
5. Run the flat-arm and amended hybrid geodesic tests only after their
   generation contracts are preregistered and independently reviewed.

The dose sweep does not discriminate salience/interface from backbone
entanglement. **Do not use it to choose a training proposal.**

Independent review invocation: local `agy`, Neon High (`--effort high`),
read-only, completed successfully on 2026-12-14.

## Final re-review

After three fix-first rounds, Neon High returned **READY** for running
`dose_cpu_repaired.py` on the existing audio as `PROVISIONAL_ACOUSTIC_ONLY`.
The final review verified exact file/role matching, geminate-roster recovery,
M000-window anchoring, explicit incomplete-arm states, missing-sample bounds,
and atomic no-overwrite publication. The scientific scope remains unchanged:
no identity claim, no codec-validity claim, and no training recommendation.

## Execution result

The final CPU run completed on worker 2 as
`~/upb-runtime/audit/research_cpu_20261214/dose_cpu_fixed_m000_v3.json`.
PXZS2, PXZS3 and PXZS4 are `COMPLETE`; PXZS1 is explicitly `INCOMPLETE`
because its six arms are absent from the runtime. The recovered M100 exports
for PXZS3/PXZS4 were produced from their existing `results.json` files; no
audio was regenerated. The scientific interpretation remains provisional
acoustic-only, as recorded in `reviews/20261214_generation/RESULTS.md`.
