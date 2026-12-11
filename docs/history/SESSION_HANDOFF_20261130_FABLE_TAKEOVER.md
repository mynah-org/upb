# UPB coordinator handoff to Fable — 2026-11-30

This is an execution handoff, not a new campaign. GPU work was left running. No R1, P5b, or additional research arm was started.

## Worker and queue state at handoff

- DGX1 (`ssh dgx`, host `spark-950f`): persistent worker restarted in tmux `upb-queue-dgx1`, commit `91fa20f`; GPU was 73% occupied. P5c full run is active:
  - queue id: `P5C-fable-causal-feature-steering-full`
  - run: `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/P5C-fable-causal-feature-steering-full-20261130T190916Z`
  - process: `/home/gabriele/fable-upb-staging/fable-experiments/p5_composition/feature_steering.py`
- DGX2 (`ssh dgx2`, host `edgexpert-944a`): persistent worker restarted in tmux `upb-queue-dgx2`, commit `91fa20f`; `R3-neon-exp2-contextual_atomic_only` is active and `R3-neon-exp2-contextual_shuffled_features` is pending. The completed `contextual_factorized` run is preserved.

Queue files are authoritative:

```text
/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_dgx1.json
/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_dgx2.json
```

The workers are independent of this session. Do not duplicate active jobs; inspect queue status and result files before intervention.

## Exact active and pending commands

DGX1 P5c full:

```bash
/home/gabriele/mynah-s2s/.venv-v2/bin/python /home/gabriele/fable-upb-staging/fable-experiments/p5_composition/feature_steering.py --model-dir /home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_v3 --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts --phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote --direction-manifest /home/gabriele/fable-upb-staging/data/mls4/train.jsonl --eval-manifest /home/gabriele/fable-upb-staging/data/mls4/eval.jsonl --contrasts /home/gabriele/fable-upb-staging/fable-experiments/examples/steering_contrasts.json --n-bins 4006 --layers 4,6,8,1,16 --alphas 1,2,4 --max-items 24 --seed 11 --seed 12 --cfg 2.0 --temp 0.3 --eos-threshold -1.0 --device cuda --out /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/P5C-fable-causal-feature-steering-full-20261130T190916Z/p5c
```

DGX2 R3 uses the same queued command, with `--arm` respectively `contextual_atomic_only` (active) and `contextual_shuffled_features` (pending):

```bash
/home/gabriele/mynah-s2s/.venv-v2/bin/python /home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder/bin/train_cpe_distill.py --arm <ARM> --model-dir /home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_v3 --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts --train-manifest /home/gabriele/fable-upb-staging/data/mls4/train.jsonl --dev-manifest /home/gabriele/fable-upb-staging/data/mls4/dev.jsonl --out <run_dir> --holdout-segments ɡ --stress-mode attach --d-enc 256 --lang-dropout 0.4 --distill-layers 4,12 --w-z 1.0 --w-layers 0.5 --w-flow 0.25 --w-eos 0.1 --steps 1500 --batch-size 8 --lr-cpe 5e-4 --warmup 100 --eval-every 250 --max-seconds 20.0 --prompt-seconds 5.0 --seed 20261201 --eval-seed 424242 --device cuda
```

Queue dependencies allow both arms after P5a status `INCONCLUSIVE`; the corrected P5a artifact is complete.

## Verified numerical results

### Corrected P5a, 1000 rows

Artifact: `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/R3-P5A-neon-corrected-layer-probe-1000rows-20261130T183407Z/probe.json`.

Schema `upb-layer-probe/2`; 57 types; fit 1135; test 1131; chance `1/57 = 0.01754386`; method null `zero_shot_top1_macro=0.000877193`, `seen_top1=1.0`. First layer above the 0.1 floor is layer 4; best layer is 10 (`0.523684`).

| layer | zero-shot top-1 | mean rank | shuffle mean (5) | shuffle max (5) |
|---:|---:|---:|---:|---:|
| -1 | 0.000000 | 24.707 | 0.003860 | 0.017544 |
| 0 | 0.000000 | 24.935 | 0.005263 | 0.017544 |
| 1 | 0.000000 | 23.151 | 0.006667 | 0.017544 |
| 2 | 0.000877 | 19.149 | 0.009474 | 0.017544 |
| 3 | 0.033333 | 13.124 | 0.005439 | 0.015789 |
| 4 | 0.183333 | 8.604 | 0.003509 | 0.017544 |
| 5 | 0.378070 | 5.920 | 0.007368 | 0.034211 |
| 6 | 0.436967 | 5.724 | 0.006316 | 0.030702 |
| 7 | 0.437845 | 5.465 | 0.007895 | 0.038596 |
| 8 | 0.477444 | 4.750 | 0.002632 | 0.006140 |
| 9 | 0.465915 | 4.516 | 0.003158 | 0.009649 |
| 10 | 0.523684 | 4.499 | 0.004035 | 0.014912 |
| 11 | 0.477820 | 4.643 | 0.004035 | 0.011404 |
| 12 | 0.503008 | 4.729 | 0.001930 | 0.006140 |
| 13 | 0.498872 | 4.789 | 0.002281 | 0.007018 |
| 14 | 0.466667 | 4.897 | 0.003409 | 0.011779 |
| 15 | 0.485088 | 4.850 | 0.003860 | 0.005263 |
| 16 | 0.469298 | 4.885 | 0.001930 | 0.003509 |
| 17 | 0.448246 | 5.042 | 0.002807 | 0.004386 |
| 18 | 0.448246 | 5.341 | 0.002982 | 0.007018 |
| 19 | 0.438596 | 5.420 | 0.002105 | 0.004386 |
| 20 | 0.400000 | 5.720 | 0.002807 | 0.005263 |
| 21 | 0.413158 | 5.630 | 0.005865 | 0.009649 |
| 22 | 0.398371 | 5.743 | 0.006491 | 0.010526 |
| 23 | 0.392356 | 5.801 | 0.005439 | 0.011404 |

The worker executed `--shuffles 5`, but the immutable `probe.json` stores only the five-shuffle mean and maximum, not the five individual values. Do not fabricate individual derangement values or rerun solely to recover them. The retained worst maximum is below 0.05 for every layer.

### R4 Neon voice-prefix diagnostic

Artifact result SHA `b2a28721cfea6dce4837216a33c97b305212d1fbac90c954bb4624ad11c33b44`; provenance SHA `7da022efa544fe56ba164b3052aff69961cd69ca54d09ebd0400d1d3440185e6`; 864 records, 12 voices, four languages, four modes, two seeds. Serving regime: cfg 2, temperature .3, EOS threshold -1, countdown 1, max frames 375, voice prompt 5 s.

Aggregated same-language natural/k2/k4/reversed: speaker cosine `.955615/.965454/.956568/.964288`; prompt-copy cosine `.844240/.796454/.808347/.777741`; cue `.796346/.803483/.800017/.599705`; duration `1.56/.96/1.20/.96` s; cap `0`.

Aggregated cross-language natural/k2/k4/reversed: speaker cosine `.954247/.960393/.960394/.962012`; prompt-copy `.824045/.819299/.806575/.791732`; cue `.793403/.801574/.804412/.780807`; duration `1.36/1.04/1.12/1.04` s; cap `.005952/0/0/0`.

Paired deltas showed speaker similarity preserved but duration shortened substantially and prompt-copy similarity generally fell. Cue deltas were not independently calibrated phonetic evidence. R4 is diagnostic/inconclusive for an accent or phonetic-causal claim.

## P5c smoke and validity gate

CUDA smoke artifact: `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/P5C-CUDA-smoke-20261130T190000Z/p5c/results.json`; rc 0, status `COMPLETE`, 48 records. It reported `missing_controls.otherfeat = [t_d,p_b,k_g,d_t]` because the one-item smoke has too few direction rows. This is expected preflight behavior and is not a scientific result.

The full run must be checked in `p5c/results.json` before interpreting any effect: `missing_controls.otherfeat` must be empty. Recognition cells remain valid only per language/contrast under the corrected scorer; recognizer failure is `INCONCLUSIVE`, not mastery or a negative. A negative additive steering result does not falsify learnable composition and does not authorize discarding P5b conceptually.

## Unresolved defects and limitations

- The old R4 queue entry failed because it referenced `/home/gabriele/tyger-lab/pocket-delta/src/pocket-tts`; the preserved R1 retry used `/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts` and completed with the diagnostic result above.
- P5a does not serialize individual derangement scores; only mean and max are available.
- R3 `contextual_factorized` completed `INCONCLUSIVE` at run `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/R3-neon-exp2-contextual_factorized-20261130T183700Z`; preserve its files and interpret its `results.json` directly. Atomic and shuffled arms are the continuing matched sequence.
- R1 was deliberately not started. The inspected DoReCo Beja quantity candidate has only two speakers (one train, one test), so it fails the existing acquisition-plan minimum of four training target speakers. Select another independently measurable outside-Mixed23 contrast or obtain a valid split before launching.
- DeepSeek B1's historical root cause remains the independent `seg_seq`/`seg_comp` vocabulary contracts with expansion only for `seg_seq`; the diagnostic index guard is not a correction. Preserve the current smoke/artifacts and use the validated external correction before any full B1 execution.

## Repository and package provenance

- Canonical repository HEAD: `3cc0555` (`add P1 retention artifact audit`), with pre-existing uncommitted campaign edits and artifacts. Do not clean them. `git status --short` includes modified `PLAN.md`, `STATE.md`, `FINDINGS.md`, `NEXT.md`, `EXPERIMENTS.jsonl`, queue manifests, and existing integration/untracked package artifacts.
- Worker-ready Fable package: `/home/gabriele/fable-upb-staging/fable-experiments/`.
- Fixed Neon package: `/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/`.
- External Fable audit/handoffs: `~/upb-independent-reviews/fable-campaign-audit/`.
- External DeepSeek package: `~/upb-independent-reviews/deepseek-experiments/`; canonical integration copy: `research/upb/integration/agentB_repr/deepseek-experiments/`.
- External Neon workspace and blueprint: `~/upb-independent-reviews/neon-experiments/`.
- Model path: `/home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_v3`; model SHA `08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`.

No long-running job was awaited. This file is the final coordinator action; Fable owns subsequent interpretation, implementation and execution.
