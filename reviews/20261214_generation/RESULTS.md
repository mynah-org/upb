# Generation-only research readout — 2026-12-14

## Verdict in one line

The verified generation block and the corrected acoustic dose readout narrow the
mechanistic hypotheses, but the C-core evaluator is still not contract-valid;
no training recommendation is promoted.

## ZS1 repaired generation

The three entries `SA-zs1r-ZS1H-EMA-GEN`, `SA-zs1r-ZS1H2-EMA-GEN` and
`SA-zs1r-ZS1F-EMA-GEN` on `dgx` were audited `VERIFIED`. They use the same
464-row, 23-language panel, matched prompt roster and 928 `(filename, seed)`
records per arm. The earlier evaluator-source mismatch is therefore an
instrument failure that was repaired, not evidence against the model.

The existing free CTC readout is exploratory and `PARTIAL` for all three arms:
15/23 language floors pass. Applying the preregistered T rule descriptively to
the readable cells gives:

| arm | trained-language median gap | unseen all-S (`lg`,`zu`) median gap | difference | status |
|---|---:|---:|---:|---|
| H hybrid | −0.014 | −0.051 | −0.037 | exploratory GOOD |
| H2 hybrid | −0.012 | −0.059 | −0.047 | exploratory GOOD |
| flat | −0.018 | −0.050 | −0.032 | exploratory GOOD |

The three values are close, the `lg` gap is negative (clean synthetic speech
can beat the noisy real floor), and there are no target/twin false-alarm rates
or paired confidence bounds. T is therefore a useful exploratory indication of
seen-type cross-language transfer, not a C-core or architecture verdict.

Generation audit receipt: worker-1
`~/upb-runtime/audit/audit_zs1r_20261214.json`, SHA-256
`b7643f9e29004a2d13407abf2a220fd9801ee24e24a72e5bf87fb5ecd4b0c30e`.

Neon High rejected two class-evaluator implementations before execution. The
reasons and the required contract are recorded in
`NEON_ZS1_READOUT_REVIEW.md`; no invalid C-core table was run or accepted.

## Dose readout

The repaired CPU readout uses current `gen_zx_tokens.jsonl` exports and M000
alignment windows. `PXZS2`, `PXZS3` and `PXZS4` are complete; `PXZS1` is absent
from the runtime and remains `INCOMPLETE`. The result is
`PROVISIONAL_ACOUSTIC_ONLY`.

At strength 1.5 versus M000, consonant spectral-centroid changes are:

| seed | zˤ | z | ðˤ |
|---|---:|---:|---:|
| PXZS2 | −3276 Hz | −683 Hz | −1056 Hz |
| PXZS3 | −3210 Hz | −1238 Hz | −959 Hz |
| PXZS4 | −3450 Hz | −766 Hz | −1200 Hz |

This is a reproducible directional dose response with substantial host
entanglement at high strength. It does not establish identity, preservation,
codec validity or compositionality; the current export has no calibrated
`decode_symbol`. Evidence: worker-2 report
`~/upb-runtime/audit/research_cpu_20261214/dose_cpu_fixed_m000_v3.json`.

## Scientific interpretation and next priority

The strongest supported mechanism is “modifier scaling drives a spectral
darkening direction that is partly target-selective but leaks into host
identity at high norm.” Alternatives still open are generic de-sibilisation,
codec distortion, nonlinear out-of-distribution norm bleed and seed
survivorship. Existing C1 hybrid counts remain exploratory because the
registered flat comparison is unreadable.

The next justified action is one new implementation-only measurement: a
pre-registered, Neon-reviewed paired minimal-pair/twin-contrast readout on the
already verified ZS1 audio and the real-speech floor, with target recall, twin
false alarm, alignment coverage, paired common-sample intervals and
missing-sample bounds. Then complete PXZS1 / the full dose curve and localise
M2b caps with calibrated VAD. Geodesic and G-ctl stay held until that contract
is stable.

No new training, deployment, upload or budget increase occurred. `I9` and
`I9-bal` remain scientifically unjustified until this measurement separates
data balance from representation entanglement.
