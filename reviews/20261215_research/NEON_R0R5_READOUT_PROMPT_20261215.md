# Independent Neon High review — R0R5 readout

Read-only scientific review. Confirm the marker and file count in the first line. Do not edit files, run commands, launch jobs, access credentials, or grant owner authorization.

## Files and measured inputs

The full R0R5 report is in `R0_R5_READOUT_20261215.md`. The exact pairing output is on dgx at `/home/gabriele/upb-runtime/readout-input-r0r5/paired_r0r5.json`, SHA-256 `6f548eed802e839f9c1ba9a7542285e9d8f2f5cb34ed508e8fcb6fa434e9ff0e`. The pairing script used was `experiments/nc1/paired_recognition.py`, SHA-256 `d34bebee55182c0fe5f0f30e5be98efc76485fed3269f71e1d921baeadc44b40`, executed through the worker CPU wrapper.

Measured facts:

- French: 100 matched items per arm, same panel and condition; FX3 2k PER `0.108921`, FX3 4k `0.144416`; FX3b 2k `0.108709`, FX3b 4k `0.143145`; real-speech diagnostic floor `0.177792`.
- Paired changes: FX3 4k−2k `+0.048553`, bootstrap 95% `[0.019479,0.093373]`; FX3b 4k−2k `+0.064422`, `[0.018841,0.129200]`; cross-seed 2k `−0.000375`, `[−0.011409,0.011126]`; cross-seed 4k `+0.015494`, `[−0.013118,0.057066]`.
- French cap counts: FX3 2k/4k `1/1`; FX3b 2k/4k `2/4`.
- Kabyle: K0L and K0Lb each 292 items/1,464 tokens; q marked rate `0.576` for both; plain-k false alarm `0.000` for K0L and `0.024` for K0Lb; real reference q/k `1.000/0.000`. Probe flags: 12 not scored, 2 abstained unmapped.
- Operationally all six R0R5 generation/score entries passed with the pinned generator/scorer hashes recorded in the report. Earlier technical failures were preserved and excluded from evidence.

## Questions

1. Are the stated French exposure and Kabyle q results correctly classified as provisional rather than promoted evidence under the UPB rules?
2. What alternative mechanisms best distinguish forgetting, overexposure/learning-rate effects, EMA/stopping, and data/panel artifacts for the French 4k degradation, using the existing artifacts before new training?
3. Is the Kabyle q result sufficient to justify a small matched retention readout, and what is the cheapest discriminating next experiment between plain continuation and balanced replay?
4. What evidence is still required before selecting a next training candidate, and what should remain explicitly unverified?

Separate measured facts, hypotheses, and recommendations. End with a clear verdict.

END OF INPUT
