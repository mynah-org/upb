# fable-experiments — executable UPB experiment packages

Staging area, written outside the UPB repository. Nothing here touched the repository, its queues, the
workers or a GPU. Authored against UPB HEAD `1449d41` and Pocket TTS source `9e8413e`.

| package | handoff | needs GPU | depends on |
|---|---|---|---|
| P1 interface migration | `P1_READY.md` | yes | a manifest with real speaker ids |
| P2 atomic vs factorised | `P2_READY.md` | yes | P1's dry run passing; ideally P1's result |
| P3 capability access | `P3_READY.md` | yes, inference only | nothing; can run now on the other worker |

Order: CPU tests → `preflight_interface.py` → P1 dry run. P3 can start in parallel immediately.

## Verification status

| check | status |
|---|---|
| `tests/test_pure.py` (segmentation, features, vocabulary contract, prompts, holdout, metrics, edits) | PASS on the authoring machine |
| `preflight_interface.py`, `plan_holdout.py` end to end on a synthetic tokenizer and manifests | PASS (blocking paths exercised) |
| `python -m py_compile` on every file | PASS |
| `tests/test_torch_contracts.py` (embedding modes, mask/EOS arithmetic, gradient paths, checkpoint round trip) | **NOT RUN** — the authoring machine runs no model code. Run first on a worker, CPU only |
| anything against the real tokenizer, model, serving decoder or data | **NOT VERIFIED** |

## Findings made while writing this (relevant to runs already done)

1. `mixed_segmentation.py` / `phonetic_interface.py` in the repository rewrite ASCII `g` to `ɡ` before
   looking up tokenizer rows. If the tokenizer's vocabulary uses the other form, those segments silently
   become created rows. Here the rewrite is explicit (`--char-map`) and the preflight reports both counts.
2. The microcorpus `speaker` field appears to be the FLEURS sentence id (first TSV column). If so, the
   "independent same-speaker prompts" added after B30 pair each target with the same sentence read by
   another person. Not verified on the data; the preflight tests for it.
3. B30/B31 trained a fresh segment table for 500 steps on 48 rows and evaluated at `cfg=1, eos=-4`. The
   duration blow-up is the expected result of an untrained key table plus that decoder regime, and says
   nothing about segment-level input. P1 keeps the pretrained rows and measures the zero-training case.
4. Stress attached to the following base (the repository's `canonical_segments`) multiplies the segment
   inventory by stress level. Here stress is its own token by default; `--stress attach` reproduces the
   other choice for comparison.

## Design decisions that differ from the consolidated plan

- One trainer for P1 and P2. The arm is a set of flags recorded in every artifact, so arms cannot drift apart.
- The distillation target is always the frozen pretrained model on tokenizer ids, including for the
  unchanged-interface control. The control therefore measures what training on this data does by itself.
- P2 holds out a segment from a *new* table instead of comparing residuals on pretrained rows. With
  pretrained rows present the factorised term has nothing to learn and no comparison is informative.
- Language information is a token, not features on every position: identical for all arms, removable, and
  the wrong-language control is one flag.
- Evaluation is free recognition with a real-speech validity floor. No forced alignment anywhere.
