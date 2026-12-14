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
15/23 language floors pass. The eight failing floors are `am`, `ha`, `hi`,
`ko`, `ru`, `rw`, `tr` and `yo`. Applying the T arithmetic descriptively to
the readable cells gives the following gaps, but the preregistered acceptance
rule is **not applicable** because the `lg` floor is broken and generated
error below the real error is not success:

| arm | trained-language median gap | unseen all-S (`lg`,`zu`) median gap | difference | status |
|---|---:|---:|---:|---|
| H hybrid | −0.014 | −0.051 | −0.037 | INCONCLUSIVE / floor broken |
| H2 hybrid | −0.012 | −0.059 | −0.047 | INCONCLUSIVE / floor broken |
| flat | −0.018 | −0.050 | −0.032 | INCONCLUSIVE / floor broken |

The three values are close, the `lg` gap is negative (clean synthetic speech
can beat the noisy real floor), and the own-voice prompts are not a controlled
cross-speaker test. There are no target/twin false-alarm rates or paired
confidence bounds. T is therefore an exploratory descriptive table only, not
evidence of success, a C-core verdict or an architecture comparison.

Generation audit receipt: worker-1
`~/upb-runtime/audit/audit_zs1r_20261214.json`, SHA-256
`b7643f9e29004a2d13407abf2a220fd9801ee24e24a72e5bf87fb5ecd4b0c30e`.

Neon High rejected two class-evaluator implementations before execution. The
reasons and the required contract are recorded in
`NEON_ZS1_READOUT_REVIEW.md`; no invalid C-core table was run or accepted.

## Dose readout

The repaired CPU readout uses current `gen_zx_tokens.jsonl` exports and M000
alignment windows. `PXZS2`, `PXZS3` and `PXZS4` are complete; the PXZS1
dose-specific token export is absent and remains `INCOMPLETE`. The PXZS1
checkpoint and its base `gen_zx` generation are present, so the absence is an
export-recovery issue, not missing model weights. The result is
`PROVISIONAL_ACOUSTIC_ONLY`.

At strength 1.5 versus M000, the original point estimates were:

| seed | zˤ | z | ðˤ |
|---|---:|---:|---:|
| PXZS2 | −3276 Hz | −683 Hz | −1056 Hz |
| PXZS3 | −3210 Hz | −1238 Hz | −959 Hz |
| PXZS4 | −3450 Hz | −766 Hz | −1200 Hz |

The complete CPU audit is in `DOSE_AUDIT.md`. It shows that the plain-z
negative control also moves directionally at every tested strength, with
strength-1.5 95% intervals entirely below zero in all three arms. This is a
negative-control/instrument problem, so **host entanglement is INCONCLUSIVE**;
the result establishes only a dose-sensitive acoustic change under the current
M000-anchored windows. It does not establish identity, preservation, codec
validity or compositionality; the current export has no calibrated
`decode_symbol`. Evidence: worker-2 report
`~/upb-runtime/audit/research_cpu_20261214/dose_cpu_fixed_m000_v3.json`,
SHA-256 `afa07d6620596687a00f9579ff2ca6b885d548a5a4d3725fffb240ee9b8f0f45`.

## Context-aware encoder geometry

Neon High reviewed the revised CPU probe and gave **PASS** for the intended
sequential run. On 12 exact singleton `zˤ` rows per checkpoint, PXZS1–4 and
PYZS1–2 show post-encoder target angles of 0.777–0.927 rad at scale 1.0 and
0.884–1.053 rad at scale 1.25. The increase from 1.0 to 1.25 is 0.108–0.127
rad. Context leakage is local. The tabulated maximum adjacent-token changes
are 0.080–0.110 at scale 1.0 and 0.089–0.122 at scale 1.25, about 15–23%
and 17–26% of the 0.47–0.52 target displacement; two-token changes are about
0.03–0.05 and three-token changes about 0.002–0.005. The same scale-1 path is checked against the
encoder's ordinary forward path, and the target-only feature contract passed.

This is **MEASURED / PROVISIONAL encoder geometry**, not an audio or identity
result. It clears the context/geometric pre-flight and confirms that a future
primary intervention must be pre-context; it does not separate backbone
entanglement from base dilution. Full method, remote paths and hashes:
`CONTEXT_GEOMETRY.md`.

## Scientific interpretation and next priority

The strongest supported new statement is narrower: modifier scaling produces
a repeated acoustic direction in the current zˤ cells, while the plain-z
negative control moves too, so the mechanism is **INCONCLUSIVE**. Open
explanations include fixed-window drift, generic de-sibilisation, codec
distortion, nonlinear out-of-distribution norm bleed and genuine host
coupling. Existing C1 hybrid counts remain exploratory because the registered
flat comparison is unreadable.

The next justified CPU actions are the arm-own alignment/drift audit of the
existing dose exports, the contract-valid paired minimal-pair/twin-contrast
readout on the verified ZS1 audio and real-speech floor, and then calibrated
VAD completion checks for M2b caps. The geometry pre-flight passes, but
geodesic and G-ctl stay held until the negative control, identity/readout
contract and reviewed pre-context launcher are stable.

No new training, deployment, upload or budget increase occurred. The
separated-channel interface and `I9`/`I9-bal` all remain held until the
negative-control and identity/readout gates separate data balance from
representation entanglement.
