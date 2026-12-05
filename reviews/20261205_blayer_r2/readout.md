# B-LAYER-MERGE R2 interference readout — 2026-12-05

## Status

The existing approved interference implementation completed on DGX2 without
retraining the backbone. Queue result:

- job: `W2-BLAYER-INTERF-R2-live-20261205`
- run: `W2-BLAYER-INTERF-R2-live-20261205-20261205T193347Z`
- queue result SHA-256:
  `cda70c7bce887c227120bac81622af94a9a726ca86710e1cace4e2851d1e14aa`
- result: `COMPLETE`, taxonomy `PASS`, selection `SELECTED`
- manifest SHA-256:
  `30297691c3bdae01869ff4b0fe1f7030ac85433fe604f0457870f3883d8be10d`
- interference implementation SHA-256:
  `e3252288b9823772738051af115e4ffcc7ba74150f4cc8b3d15c2ea44f98ff5e`
- source model SHA-256:
  `08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`
- tokenizer SHA-256:
  `d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f`

The generic queue artifact verifier was not applicable because its old expect
file points at the superseded staging directory. The run's own manifest,
selection/build bindings, and CPU safetensors load were checked directly. Each
of LS/NMS/Sparse contains 97 keys and 306,093,056 parameters. This is an
artifact-integrity check, not an acoustic validation.

## Frozen selection

The preregistered rule selected:

`A_23, A_3, A_2, A_4, A_7, HK_22`

The selected LS training-loss deltas were:

- balanced target/Kabyle/replay: `[-0.003300, -0.003992, -0.002681]`
- NMS scale: `0.913405733981489`
- selection gap: `ta_M−B11=+0.017278`, `kab_M−KC=+0.014405`,
  `rep_M−base=−0.023129`

The rule also produced a sparse candidate with operations
`A_13, A_21, A_1, A_5, A_17, HK_6` and common alpha
`0.4902331978082657`. The generated candidate hashes are:

| candidate | SHA-256 |
|---|---|
| LS | `ea7a4fa88a1ee9d16021bfcdf4251d37b335abc20e8a275f4abdefa7fad5a542` |
| NMS | `8e4c6d3c6ece58f500510181ab0fc59949e4a47a8fdc014b258a1de0d3b3d8d2` |
| Sparse | `67e2509bae23c807b041a52b7cd60fd7169e7dac492a9c20d1c742ad40d15822` |

## Acoustic contract result — 2026-12-05

The matched evaluation completed technically:

- run: `W2-BLAYER-EVAL-R2-live-20261205-20261205T194156Z`
- queue result SHA-256:
  `d33a7639e55620785b33b51476f3b72094e26d88bad06535dbaa4d28ae37d8bd`
- result: `COMPLETE`, taxonomy `PASS`, label `RESEARCH_ONLY_EOS_LIMITED`
- dev/stress/DEVX stages completed; the 36-clip control tie was `36/36`
  bitwise-identical
- evaluation manifest SHA-256:
  `7bc1253cbb8a58ee36be308662805739b80a60aeea646130e8bfcba6700114c1`
- parity JSON SHA-256:
  `5e4009b51c8a11791989cb0bfb229b482fb3387e65521d906e95673e932770b8`

The existing XLS-R recognizer produced `PARTIAL` readouts rather than a
complete paired scientific comparison. On dev, 14 language cells were valid
(`cs,de,en,es,et,fr,it,lg,nl,pt,rw,sn,sw,xh`); Kabyle, Tamil, Amharic,
Hausa, Hindi, Korean, Russian, Turkish, Yoruba and Zulu cells were not
calibrated/valid for the contrast claim. The scorer emitted no paired PER
deltas. Weighted exploratory PER over the valid dev cells was approximately
`base .2468`, `LS .2882`, `NMS .2863`, `Sparse .3113`; these are not causal
paired estimates and do not qualify an acoustic or universal-backbone win.
Stress calibration was valid only for `fr,es,nl,it`, again without paired
deltas. The selected candidates therefore remain research artifacts with a
technical PASS and a scientific `INCONCLUSIVE`/measurement-limited result;
they are not promoted or used as a new backbone parent.

## Next measurement

Because the rule selected a candidate, the existing preregistered evaluation
step is now running as
`W2-BLAYER-EVAL-R2-live-20261205`. It will execute the unchanged generator on
the pinned dev, stress and DEVX panels, verify the 36-clip bitwise tie, and run
the existing PER readout. Until that result is complete, this remains a
training-loss/interference signal and not a universal-backbone or acoustic
merge win.
