# UPB session handoff — 2026-11-30

## Persistent research goal

Build and experimentally validate a compact Universal Phonetic Backbone prototype by reorganizing, reusing and extending Pocket TTS's pretrained acoustic knowledge. The target is one shared acoustic model that acquires, reuses and composes phonetic capabilities independently of the acquisition language, with minimal language-specific resources and serving overhead. Demonstrate measurable acoustic improvement or phonetic composition on held-out contexts and speakers while preserving intelligibility, neighboring phones, voice cloning, EOS stability and streaming suitability. Continue the canonical plan at `dfb9a98`; preserve immutable checkpoints/releases and do not treat diagnostics, infrastructure, proxies or a single contrast as completion.

## Final verified execution state

Both remote queue workers and both scientific processes were alive at the final check. No process was stopped and no queue was modified.

| Worker | Persistent queue/runtime | Scientific job | Latest progress | State |
|---|---|---|---|---|
| DGX1 (`ssh dgx`) | queue `/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_dgx1.json`; runtime `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1` | `FABLE-P4-MLS-GPU-es-trill-replay-20261130T161549Z` | step 1250/1500; flow 0.2760; preserve 0.00239; EOS 0.00564 | `RUNNING`, PID 3722876, GPU occupied |
| DGX2 (`ssh dgx2`) | queue `/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_dgx2.json`; runtime `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2` | `FABLE-P1-MLS-GPU-compact-20261130T162311Z` | step 750/1000; compact share 1.0; flow 0.3199; distill 0.00183; EOS 0.04040 | `RUNNING`, PID 2398531, GPU occupied |

The persistent queue workers are separate long-lived processes (`queue_worker.py`) and continue after this coordinator session ends. The active jobs use the worker Python at `/home/gabriele/mynah-s2s/.venv-v2/bin/python` and model `/home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_v3` (sha256 `08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`).

## Pending queue entries

- DGX1: `FABLE-P4-MLS-GPU-es-trill-local-contrast` is `PENDING`; `FABLE-P4-MLS-GPU-es-trill-eval` is `PENDING`. They are operationally downstream of the replay artifact, then local-contrast output, respectively. The serialized queue currently has no explicit `depends_on` values for these entries; do not infer readiness from status alone. Inspect required artifacts before interpreting or manually repairing a transition.
- DGX2: `FABLE-P1-MLS-GPU-free-running-retention` is `PENDING` and is downstream of the compact P1 training/checkpoint. Do not launch a duplicate.
- Existing historical queue entries remain preserved. Do not edit immutable releases or clean unrelated untracked integration directories.

## Latest validated findings and interpretation

- Fable P1 real-model CPU preflight and GPU smoke/control/mixed arms verified the contract: original-ID parity max abs 0.0, trainable embedding gradient present, no frozen/teacher gradients. P1 control, mixed and compact training are implementation/training evidence only until free-running evaluation completes.
- Current P1 compact run is actual interface training with pretrained rows and the corrected contract; it is not evidence of phonetic success yet.
- Fable P4 smoke passed the implementation gate. The active `replay_only` run is a drift/preservation control (no acquisition loss), not a phonetic-acquisition claim. The pending contrast/evaluation must use acoustic/listening/preservation/EOS evidence; Spanish tap/trill CTC recognition alone is invalid.
- P3a teacher-forced localization/accessibility did not promote: unrelated controls were often as strong as target contrasts. P3b was a serving-parity/infrastructure failure, not a model negative; do not bypass it.
- P5 layer probes show text-position/segment-related linear structure, with sampling-size sensitivity (1000-row reproduction best layer 9 versus the old 300-row artifact best layer 23). This is not causal alignment evidence.
- DSA4R2 is a valid retention/EOS diagnostic but not a success claim: about 31% frame caps and severe student CFG1 duration inflation versus teacher CFG2; no ASR promotion.
- C28–C30 remains bounded positive evidence for factorized framewise `/d/` composition: +0.270 and positive in 96.5% of 142 pairs. Surrounding preservation is incomplete and `/ɡ/` ablation remains pending. Do not generalize this mini-model result to end-to-end Pocket without the controls.
- Corrected MLS manifests contain real reader IDs, 1087/240/240 train/dev/test rows, 147 readers and reader-disjoint splits; the utterances were nevertheless in Mixed23 base training, so “held-out speaker” is experiment-level, not pretraining-level.
- Spanish tap/trill recognizer labels are unusable for absolute PER (tap is transcribed as `r`); use calibrated acoustics/listening. Italian geminate labels are two `r` tokens, so that donor path is empty. `pː` is the safer rare-segment holdout for P5.

Historical results remain preserved in `EXPERIMENTS.jsonl`, `FINDINGS.md`, `STATE.md` and `NEXT.md` with their validity/confound classification. No negative was deleted or retroactively invalidated.

## External packages and integration

- Fable: local staging `~/fable-upb-staging/`; remote package `/home/gabriele/fable-upb-staging/fable-experiments/`. P1/P3/P4/P5 packages were CPU-preflighted against the real model/tokenizer/serving decoder and MLS data on both workers. The corrected word-boundary marker contract and real reader manifests are in use. Active GPU integration uses Fable P1/P4 helpers without rewriting the package.
- DeepSeek: `~/upb-independent-reviews/deepseek-experiments/`; verified components include shared preprocessing/vocabulary contracts, pretrained-row initialization checks, device-safe expansion, B1 rekey-gap controls and B2 feature-direction diagnostics. Do not rerun failed C02/B1 arms unchanged.
- Neon: `~/upb-independent-reviews/neon-experiments/`; preserved Exp1/Exp3 guidance and causal packages, research blueprint and appendices. C01 recovery and Exp3 directions remain available but are not currently occupying either GPU.
- Fable/DeepSeek/Neon review and package artifacts remain external references; the canonical coordinator owns only the queue and ledger.

## Next scientific decisions on resume

1. Wait for the two active runs to terminate through their persistent queue workers; inspect terminal artifacts and hashes before any interpretation.
2. If DGX1 replay completes cleanly, allow local contrast and then P4 evaluation to run. Treat replay as a control; promote only if the acquisition arm later improves calibrated free-running acoustics while preserving carriers, voice, intelligibility and EOS.
3. If DGX2 compact completes cleanly, allow the queued P1 free-running retention evaluation. Compare against control and mixed arms using the corrected serving decoder; classify teacher-forced/distillation gains separately from free-running evidence.
4. Record one concise ledger entry per terminal run and validate JSONL. Do not start new GPU work until these results are classified, except for a specifically justified complementary arm.
5. The next architecture choice is between continuing the verified compact-segment/interface path and adding matched factorized composition or acquisition supervision. Use held-out contexts/readers and calibrated acoustics; do not promote based on CTC occupancy, global duration, attention sharpness or selector confidence.

## Resume commands and invariants

Use `ssh dgx` / `ssh dgx2` and inspect the exact queue files above. Do not launch direct duplicate GPU commands. Keep exclusive GPU ownership per queue worker. Preserve model sha, tokenizer fingerprint `29b32767f9a7f91be7517eacd6563185dd242db57815673290e11b14faa5124c`, manifests and checkpoint hashes. The current nested repository HEAD before this handoff was `2ef3ef8` (`record completed mixed interface training`); unrelated worktree modifications/untracked integration artifacts are user-owned and must not be cleaned.
