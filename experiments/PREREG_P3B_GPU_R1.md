# P3b GPU R1 — contrastive guidance and relabelling

Status: preregistered after technical completion of P3a-GPU-R1, 2026-12-05.

## Question

Does free-running contrastive guidance selectively change a requested phonetic
contrast, rather than producing a generic perturbation? P3a established the
teacher-forced access baseline; P3b tests the serving sampler. This is a
bounded diagnostic, not a training run and not a release claim.

## Fixed design

- Worker: DGX2, one visible GPU, `cuda`.
- Model: Mixed23/UPB `hf_v3`, model SHA
  `08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`.
- Data: `fable-upb-staging/data/mls4/eval.jsonl`, manifest SHA
  `4261db18496bd6a56354143b23676f93e9e49849688e727491ed07a03b49b17f`.
- Contrasts: `cross-audit/fx-test/examples/contrasts_mls.json`, SHA
  `1addb8d018e860b0ac95d6f4c1da26ba332761f1ed516d19b14fc2780b02b980`.
- Script SHA: `contrastive_guidance.py`
  `ab86f3dae49c2853b2a8365eeb2dbd651cfe2e006471ca3a7aed34458689fd53`.
- Pocket source: `tyger-lab/pocket-delta/src/pocket-tts`, commit
  `a4a6054db281f0f34f3d44d626a972a44560dc83`.
- Config: `n_bins=4006`, `max_frames=160`, `max_items=2` per contrast,
  guidance gammas `0.5, 1.0, 2.0`, seeds `11, 29`, serving parity on two
  items, default temperature/CFG/EOS unless recorded otherwise.

## Gates and interpretation

The run is technically usable only if the serving-parity check passes, output
records are complete, and EOS/cap/duration fields are retained for every
condition. The `control_g2` condition is a specificity control: a change there
without a target-specific change is a generic perturbation. Internal traces,
duration and EOS are diagnostic only. A free-running phonetic claim requires
the pinned independent recognizer or a calibrated STIT acoustic evaluator on
the saved WAVs; otherwise the result is `INCONCLUSIVE`/`UNSUPPORTED`.

No weights, manifests, tokenizer files or immutable revisions may be changed.
No retraining is permitted. All WAVs, raw traces, failed/capped records,
effective serving configuration and source identity must be preserved.

