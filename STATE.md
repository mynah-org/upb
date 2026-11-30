# UPB research handoff state

Snapshot: 2026-11-30, after the Dual-DGX queue infrastructure verification.
No new experiment was started for this handoff.

## Canonical repositories

- Local authoritative path: `research/upb_dual_dgx/`.
- Branch: `upb-dual-dgx-research-20261129`.
- Current commit: `7fa282e` (`Add complete UPB research handoff`).
- Persistent worker implementation commit: `91fa20f`; the already-running
  workers intentionally retain that code commit and are not restarted for this
  documentation-only handoff.
- Parent release repository and release branches are untouched.
- Vast research checkout HEAD: `daf8d3e` (`finalize phase9 export reference`),
  preserved on both DGX evacuation trees under `upb-remote/.git`.
- Official Pocket-TTS source used by Vast: `9c26eb08dcdc4b2bcec88036f0e97f55db676610`.

Immutable model and tokenizer:

- Mixed23 model SHA-256:
  `08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`.
- tokenizer SHA-256:
  `d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f`.
- HF snapshot: `gabrione/pocket-tts-phonemes-multilang`, `v3-wip`, endpoint
  step 14250. No public HF reference was modified.

## Machines and persistent processes

| machine | host/IP | hardware | free disk | active process |
|---|---|---|---:|---|
| DGX1 | `spark-950` / `192.168.1.94` | aarch64, NVIDIA GB10 | ~1.1 TB | `upb-queue-dgx1`, `upb-runtime-collector` |
| DGX2 | `edgexpert-944a` / `192.168.1.95` | aarch64, NVIDIA GB10 | ~669 GB | `upb-queue-dgx2` |

No training or evaluation subprocess is currently running. The two queue
workers are alive and idle for their configured 12-hour window. The collector
is alive on DGX1 and successfully pulls DGX2 over `192.168.1.95`; its last
heartbeat had `peer_error: null`.

Worker commands use `/home/gabriele/mynah-s2s/.venv-v2/bin/python`, coordinator
path `/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx`,
research root `/home/gabriele/upb-remote-evacuation-20261129/upb-remote`, and
runtime root `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/`.
The worker and collector command lines include canonical commit `91fa20f`.

## Queue and runtime state

- DGX1 queue: A05, A08, A09, A10, A11 and A12 completed as
  `INCONCLUSIVE`; historical A01–A04/A06/A07 are preserved as
  `COMPLETE_HISTORY`.
- DGX2 queue: B10 and B11 completed as `INCONCLUSIVE`; B01–B04/B06–B09 are
  `COMPLETE_HISTORY`; B05 is explicitly `SKIPPED` because no canonical
  shared-vs-independent trainer was available.
- Runtime roots:
  - DGX1: `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1`
  - DGX2: `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2`
  - merged: `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared`
- The merged `shared_registry.jsonl` contained 18 run records at handoff,
  including superseded runs with older provenance. Do not delete them.

## Checkpoint and dataset locations

Large assets are not duplicated in the local branch. They are present on both
DGX evacuation trees where applicable.

- Vast/Mixed23 checkout: `/home/gabriele/upb-remote-evacuation-20261129/upb-remote`.
- Vast source: `upb-remote/.work/upb-remote/`; local copy is
  `scripts/vast_phase1_9/`.
- HF model/tokenizer: `upb-remote/hf_v3/`.
- Spanish/Italian FLEURS microcorpus: `upb-remote/datasets/microcorpus/`.
- DoReCo quantity: `upb-remote/datasets/doreco_quantity/`.
- DoReCo Beja quantity: `upb-remote/datasets/doreco_beja_quantity/`.
- Vast phase artifacts: `upb-remote/artifacts/phase1...phase9*/`.
- Blind set and private mapping: `upb-remote/artifacts/blind_set/`.
- Dual-DGX Worker A checkpoints: `worker-a/a03_flow_only/`,
  `worker-a/a06_hidden/`, `worker-a/a07_causal/`, `worker-a/context_a04/`,
  `worker-a/eos_preserve/`, `worker-a/eos_timeline/`.
- Dual-DGX Worker B checkpoints: `worker-b/2x2/`, `worker-b/context_holdout/`,
  `worker-b/ctc_r_repair/`, `worker-b/same_speaker/`,
  `worker-b/speaker_conditioned/`, `worker-b/unseen_speaker/`.
- Important disposable full-model files on DGX2:
  `upb-remote/artifacts/phase6_full_diag/mixed23_beja_full_100.safetensors`
  and Phase 7 checkpoints at
  `upb-remote/artifacts/phase7_full_diag_long/`.
- XLSR and Allosaurus evaluator assets are under `hf_models/` and
  `evaluator-runtime/`; Parselmouth was not successfully installed on ARM64.

## Immediate next actions

1. Read `FINDINGS.md` and `EXPERIMENTS.md`; treat the current result as no
   promoted phonetic repair.
2. Verify whether the persistent workers should be left running or stopped by
   the owner; do not duplicate them.
3. For scientific continuation, first improve/validate an independent
   generated-speech evaluator or choose a better measurable capability. The
   strongest next candidate is explicit text-derived timeline conditioning,
   but its Phase 8 signal is exploratory and Phase 9 preservation regularizer
   was negative.
4. Before any new GPU run, record a new hypothesis/control in `PLAN.md`, a
   queue entry, and `EXPERIMENTS.jsonl`; do not repeat static residuals,
   uncalibrated duration proxies or identical timeline pilots.
