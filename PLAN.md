# UPB Dual-DGX Campaign

Canonical local research repository branch:
`upb-dual-dgx-research-20261129`, initial commit `44533d9`.
The parent release repository is read-only in this environment and is not
modified. `.work/upb-dual-dgx/` is an execution mirror; this directory is the
authoritative source and registry.

Status: active. Immutable Mixed23 parent: SHA `08d0698a...840d7e`; tokenizer
SHA `d2acc81a...1f7d66`.

## Workstreams

- DGX1 / Worker A: Pocket timeline conditioning, explicit occupancy/progress,
  local preservation/EOS controls. Results must remain under the worker-A
  directory.
- DGX2 / Worker B: factorized phonetic acquisition laboratory, positive control,
  then one held-out composition test. Results must remain under worker-B.
- Coordinator: shared evaluator contract, hashes, matched denominators, GPU
  ledger, cross-worker comparison and consolidation.

## Gates

1. Preflight GPU/storage/runtime and immutable hashes: PASS on both DGX.
2. No new run may modify `hf_v3`, tokenizer or release worktrees.
3. A waveform/latent change is exploratory until independently calibrated;
   promotion requires local contrast evidence plus neighboring-content, EOS and
   held-out checks.
4. Every run records seed, parent hash, data manifest/hash, trainable parameter
   count, effective steps, GPU time, peak VRAM, output denominator and failures.

## Queue

- [done/exploratory] Worker A: contextual Pocket timeline intervention; altered
  trajectories but failed duration/preservation stability.
- [done/exploratory] Worker B: cross-speaker factorized mini-lab; weak
  generalization and no calibrated promotion.
- [done/exploratory] Worker B: same-speaker diagnostic; improved latent error,
  confirming speaker variation as a confound rather than phonetic success.
- [done/exploratory] Worker B: matched 2x2 atomic/factorized ×
  speaker-conditioned/unconditioned mini-lab; explicit speaker factor reduced
  held-out latent error, but decoded short/long controls had identical length
  and no phonetic promotion.
- [done/negative] Worker A: free-running evaluation of EOS-aware timeline arms.
- [next] Worker B: run decoded-audio calibration checks, then use a held-out
  base-phone quantity split or a better-calibrated contrast; do not escalate
  latent loss alone.
- [done/diagnostic] Worker B: CTC posterior calibration on Spanish `r`/`ɾ`.
  Exact aligned-frame AUC was 0.75 (8 `r`, 46 `ɾ`), but local-window AUC
  dropped to 0.639 and 83.3% of spans were one frame; labels remain
  transcript-derived forced-alignment labels. This is not a promotion metric.
- [next] Worker B: choose a contrast with independently inspectable acoustic
  evidence or prepare blind native comparisons; do not escalate Spanish `r`
  on the current one-frame CTC proxy.
- [done/negative] A01 terminal-EOS and A02 EOS-preservation controls: neither
  achieved local quantity control; do not spend further steps on EOS loss alone.
- [done/inconclusive] A03 matched flow-only control: target teacher-forced
  losses decreased, but free-running durations remained unstable and global;
  EOS-aware terms were not the sole source of the drift.
- [done/inconclusive] A06 later flow-hidden injection after `cond_embed`:
  causal and lower-parameter than A03, but free-running duration ordering still
  failed. Do not promote hidden-space trajectory changes as phonetic control.
- [done/inconclusive] A07 causal current-state controller with elementary
  recurrent memory: JVP-compatible and timestamp-free at inference, but still
  unstable across seeds. GRUCell was rejected operationally because fused
  forward-mode AD is unsupported on GB10; the replacement recurrence is saved.
- [done/exploratory] B04 Spanish/Italian microcorpus baseline and blind
  material: 40/40 generations; current CTC calibration remains too weak for
  promotion.
- [done/inconclusive] B03 held-out `h`-context composition: contextual inputs
  improved global MSE but worsened the held-out target metric; no transfer
  claim.
- [next] B05 select a second capability only after defining a real-speech
  calibration/control, rather than optimizing another latent proxy.
- [done/inconclusive] B05 CTC-span Spanish `r` pilot: alignment enabled the
  run, but short-span target aggregation and calibration were insufficient for
  a repair claim.
- [done/diagnostic] B06 repaired empty-target aggregation and re-evaluated B05;
  the target flow loss is finite, while generated CTC remains forced-label
  evidence only.
- [next] B07 select a capability with an independent acoustic evaluator, or
  obtain blind native comparisons; do not keep escalating Spanish `r` on the
  current proxy.
- [done/diagnostic] B07 CTC posterior separation calibration: moderate exact
  separation but weak locality/independence; no Spanish-r promotion.
- [next] B08 select a capability with an independent acoustic evaluator, or
  obtain blind native comparisons; do not keep escalating Spanish `r` on the
  current proxy.
- [done/negative] B08 audit of the existing Italian quantity path: the six
  `kː`/`tː` CTC target spans were all one frame, so this microcorpus cannot
  supply independent duration supervision or promotion evidence.
- [done/negative] B09 Allosaurus IPA calibration on 169 annotated Beja targets:
  the recognizer executed, but its decoded vowel duration gave AUC 0.523
  (123 valid targets), so it is not a promotion evaluator.
- [next] Worker A: only after a usable positive control, compare an EOS/local
  preservation-conditioned timeline; do not repeat static residual or
  unregularized occupancy runs.
- [active] Coordinator: evaluator calibration, hashes, matched denominators,
  GPU ledger and consolidated blind material.

Queue manifests: `queues/dgx1.json` and `queues/dgx2.json`. Entries are
dependency-aware; a pending entry is not claimed as executed until its command,
artifacts and evaluation record exist in `EXPERIMENTS.jsonl`.

## Persistent execution infrastructure (active)

The canonical branch contains `scripts/queue_worker.py` and
`scripts/runtime_collector.py`. The persistent manifests configure 12 DGX1
entries and 11 DGX2 entries. Workers run independently in tmux, preserve
historical entries, progress pending entries after PASS/FAIL/INCONCLUSIVE
results, and write per-run provenance, logs, result hashes, resource snapshots,
timeouts and checkpoints. DGX1's collector best-effort merges both ledgers into
one shared JSONL snapshot. This infrastructure status is not an experiment
promotion claim.
