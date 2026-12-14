# Neon High code review — Stage 0 / A0-A1 prosody block

Review the actual proposed source and tests independently before any GPU work.
This is a high-risk change because it modifies the training contract, encoder
schema, inference featurisation and budget guard.

Scope:

- `upbn/schema_v3.py`
- `upbn/phonetics_v2.py`
- `upbn/encoder.py`
- `upbn/train.py`
- `scripts/eval_upb_native.py`
- `inference/upb_tts.py`
- `experiments/prosody/build_manifest.py`
- `experiments/r9/v3/budget_guard.py`
- `tests/test_upbn_encoder.py`
- `tests/test_prosody_manifest.py`
- `tests/test_budget_guard_refusals.py`

The owner authorised Stage 0 and two matched fresh anchors A0/A1 with a hard
4.4 GPU-hour ceiling, but training must not start unless this review gives a
GO or GO-with-changes and the implementer reconciles every blocking finding.

Questions:

1. Is `boundary_mode="typed"` actually distinguishable in the features and
   guaranteed to reach the backbone, while `boundary_mode="none"` preserves
   the old base schema? Are checkpoint load and inference paths consistent?
2. Does the `word_final` repair put the flag on the final phonetic segment and
   avoid uncontrolled A0/A1 differences? Check punctuation-only and
   punctuation-attached words.
3. Does the manifest builder prove source/IPA word alignment, preserve audio,
   speaker, split, stress, tone and exact IPA sequence, and fail closed on
   ambiguous punctuation or missing source rows? Is its receipt sufficient?
4. Does training consume the same matched manifest for A0/A1 and record the
   boundary mode, receipt hash and segmenter policy?
5. Does generation consume boundary metadata, including parity checks, or can
   A1 silently generate without its typed boundaries?
6. Does the budget guard `-`/stdout fix preserve atomic file writes and fail
   closed? Identify any bypass or untested mutation.
7. List exact required fixes/tests. Classify each finding as blocking,
   non-blocking, or an unverified hypothesis. End with GO, GO_WITH_CHANGES or
   NO_GO. Do not launch jobs or edit files.

The scientific comparison is A0 plain versus A1 typed boundary from the same
original foundation, rows, prompts, seed, schedule and decoding contract. No
duration loss, trimming change, adapter or inference-time silence insertion is
part of this block.
