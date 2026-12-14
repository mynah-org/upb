# E1 — dose timing and plain-z negative-control stratification

**Level:** scientific exploration only (`EXPLORATORY`).

**Question:** does the large apparent acoustic shift of a plain `z` under the
highest dose persist when the target audio is measured at its own alignment or
at a locally matched sibilance peak?

## Reproducibility

- Script: `explore_dose_timing.py`, SHA-256
  `7bd42abb754646a361101501141457fc1a7e1be4db6bcccb028273f19a658a72`.
- Worker: `dgx2`; CPU wrapper only, no GPU job.
- Inputs: existing `PXZS2`, `PXZS3`, `PXZS4` M000 and M150 token exports and
  generated audio under the worker's NC1 runtime.
- Output: worker artifact
  `~/upb-runtime/audit/research_cpu_20261214/explore_e1/e1.json`, SHA-256
  `72b6dfb36929e287a0b7cfb5802241e9dc66d5bb44f8076f6fde3bfe13651a83`.
- Neon reviewed the script before execution; the fixes are recorded in
  `NEON_E1_CODE_REVIEW.md`.

The script pairs the same filename and token index across M000/M150, checks
file identity and role, uses M000 centres for the primary comparison, retains
the target's own centre only when available, and performs a symmetric local
peak search on both arms. Every file in this block contained a zˤ context;
there were no `none` or `other_emphatic` strata.

## Readout

Values are mean target-minus-M000 differences. Centroid is Hz; sibilance is a
share. `fixed` uses the M000 centre for both arms, `own` uses M150's own centre
for the target, and `peak` compares independently selected local peaks on both
arms. Each seed had 24 attempted and 24 measured tokens in total (9 before,
15 after), with no failures.

| seed | stratum | centroid fixed | centroid own | centroid peak | sibilance peak |
|---|---|---:|---:|---:|---:|
| PXZS2 | before zˤ | −443 | −53 | −250 | −0.074 |
| PXZS2 | after zˤ | −827 | −24 | −53 | −0.084 |
| PXZS3 | before zˤ | −446 | −4 | −522 | −0.118 |
| PXZS3 | after zˤ | −1,714 | +2 | +3 | −0.012 |
| PXZS4 | before zˤ | −347 | −66 | −277 | −0.123 |
| PXZS4 | after zˤ | −1,017 | −271 | −127 | −0.024 |

## Interpretation

The fixed-centre after-zˤ centroid shift averages about −1,186 Hz across the
three seeds, but the own-centre shift averages about −98 Hz and the symmetric
peak shift about −59 Hz. This is consistent with a substantial timing/window
component and supports Neon’s M1 hypothesis as a useful next mechanism test.
It does not prove attention desynchronisation: the before-zˤ stratum also moves
at fixed centres, and two seeds retain a residual peak-centre shift. The small
negative peak sibilance differences do not establish identity loss or recovery.

This is not a calibrated identity evaluator, does not compare real speech, and
does not establish a model or architecture advantage. The next cheap
discriminator is teacher-forced attention/representation tomography, with the
same token pairing and an explicit no-emphasis control if such rows are
available.
