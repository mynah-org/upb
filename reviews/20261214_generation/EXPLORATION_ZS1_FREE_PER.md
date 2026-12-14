# Exploratory ZS1 free-recognition paired PER

**Level:** scientific exploration only. This is the existing free phone-error
reader, not the registered C-core/twin evaluator. It uses the same saved
`recognition.json` items and compares each hybrid parent with the flat parent
on paired filename/seed units.

## Reproducibility

- Reader: local `experiments/nc1/paired_recognition.py`, worker copy SHA-256
  `d34bebee55182c0fe5f0f30e5be98efc76485fed3269f71e1d921baeadc44b40`.
- Worker: `dgx`, CPU wrapper only; condition `upb_true_cfg2`.
- Output: `~/upb-runtime/audit/research_cpu_20261214/zs1_paired_free_per.json`,
  SHA-256 `ec022c9d635f5224bb8a7877dddce1210908c852c068abe2caa9020ef1a8a465`.
- 464 sentences × 2 seeds per arm; the recogniser's real-speech floor marks
  157 sentences/314 items as uncalibrated, leaving 307 sentences/614 items in
  `ALL_CALIBRATED`.

## Paired result

Positive change means the hybrid has higher free-recognition PER than FLAT.

| comparison | all items | calibrated languages only |
|---|---:|---:|
| HYB-G1 − FLAT | +0.0054 [0.0006, 0.0104], sign p=.034 | +0.0058 [−0.0005, 0.0120], p=.126 |
| HYB-G2 − FLAT | +0.0008 [−0.0039, 0.0055], p=.884 | +0.0025 [−0.0034, 0.0082], p=.513 |

The paired frame-cap counts were G1 48 vs FLAT 36 and G2 38 vs FLAT 36;
these are accounting signals, not an EOS or architecture verdict. A few
per-language intervals are nominally non-zero, but the panel is small and
multiple languages are read through a single recogniser with failed real-speech
floors.

## Interpretation

There is no exploratory free-PER advantage for either hybrid parent over the
flat parent. G1 is slightly worse on the pooled unfiltered table, while G2 is
indistinguishable. This does **not** refute compositionality: free CTC PER
strips the very modifiers and tied segments needed by the registered C-core
question, and does not report exact/nearest/other/deletion or twin false alarm.
It is a useful negative/neutral screening result that lowers the priority of
claiming a broad hybrid advantage before a valid segment-preserving evaluator
exists.
