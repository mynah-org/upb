# P3a GPU R1 — teacher-forced phonetic capability access

Status: preregistered before DGX2 execution, 2026-12-05.

## Question

Does the frozen Mixed23/UPB backbone distinguish selected phonetic symbol pairs in
real MLS speech when the text is counterfactually edited, and is the difference
localized near the edited segment? This is a teacher-forced access diagnostic. It
is not free-running acoustic evidence and cannot by itself establish phonetic
realization, intelligibility, speaker preservation, or release readiness.

## Fixed design

- Worker: DGX2, one visible GPU, `cuda`.
- Model: `upb-remote/hf_v3`, parent SHA
  `08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`.
- Data: `fable-upb-staging/data/mls4/eval.jsonl`, 480 rows, reader-disjoint
  from the experiment training split; manifest SHA
  `4261db18496bd6a56354143b23676f93e9e49849688e727491ed07a03b49b17f`.
- Contrasts: `cross-audit/fx-test/examples/contrasts_mls.json`, SHA
  `1addb8d018e860b0ac95d6f4c1da26ba332761f1ed516d19b14fc2780b02b980`.
- Script SHA: `tf_counterfactual.py`
  `86b2ea6171553a1cab973cbc086ceccc0616a901eccdaec001647f8c8415edf3`.
- Pocket source: `tyger-lab/pocket-delta/src/pocket-tts`, commit
  `a4a6054db281f0f34f3d44d626a972a44560dc83`.
- STIT source tree fingerprint:
  `2007dd9bb2db4c886811eb02a35fb3159327a97417189dff8303c98278330650`.
- Sampling: seed 11, two identical-noise draws, at most 8 items per
  contrast/language/direction, 20 s maximum utterance, 480 ms locality window.

## Controls and interpretation

The `control_a_i` contrast is a validity control. If its paired true-vs-edit
loss difference is not positive and localized in both directions, the affected
run is invalid rather than a model negative. For a non-control contrast, a
directional access signal requires positive paired loss difference in both
directions and locality above the flat-profile chance level. Results remain
exploratory because the metric is teacher-forced and is not an independent
acoustic evaluator. Missing, malformed, capped, or failed rows stay in the
attempted denominator and are reported explicitly.

No weights, manifests, tokenizer files, or immutable revisions may be changed.
No retraining is permitted in this experiment. The output must retain raw item
records, exclusions, aggregate values, environment/source identity, and the
exact command line.

