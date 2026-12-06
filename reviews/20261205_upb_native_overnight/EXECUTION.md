# UPB-native overnight execution record

Status: RUNNING (started 2026-12-05 UTC; controlled continuation active)

This is the execution record for the preregistered UPB-native foundation pilot in
`reviews/20261205_sol_g2p_foundation/REPORT.md`. It is not a replacement roadmap.

## Matched arms

| Arm | DGX | Run | Representation | Parent | Host holdout |
|---|---|---|---|---|---|
| C | DGX1 (`ssh dgx`) | `UPB-NATIVE-C-OVERNIGHT-R1-20261205T220341Z` | contextual factorized UPB | original Pocket TTS English 24L | `rw` |
| B | DGX2 (`ssh dgx2`) | `UPB-NATIVE-B-OVERNIGHT-R1-20261205T220345Z` | conventional atomic control | original Pocket TTS English 24L | `rw` |

Both runs use the same donor panel (`en,it,hi,xh,yo,sw,cs`), manifests, exposure,
seed `20261205`, evaluation seed `424242`, batch size 8, backbone LR `1e-5`,
encoder LR `5e-4`, warmup 200 and full joint backbone/interface scope. `rw` is
excluded from acoustic training and is reserved for the exploratory composition
probe.

## Pinned identity

- Trainer commit: `3c6e3c1`
- Trainer SHA-256: `7a64253f99f820c6079928589197e63f54f0eb7f516fdf5406f8b05a9060b6d3`
- Parent revision: `kyutai/pocket-tts@db04f0e653473e5c7333c69686ac92b7460b0c1d`
- Parent model SHA-256: `778b53dbb241068107362d9fc73e53751f5f1176ac4b690a7f96b4ad7d8b9f9a`
- Tokenizer SHA-256: `f498428e1eafee50492f7be13dc9bfafcfc12e508cd0eb1b01c92ecd5d8c6687`
- Train/dev/test manifest SHA-256: `3e202b72d9aa2baeafc2259fd22bc0f26960e43194c68734e97d3fd7a6cd595d` /
  `5c1523ee478c9721af1ee6ad229bb93415efece39d25484de32db7715efab38d` /
  `1f8c55637775cc3512b8c93c87c3a3d578e8d5e3f9214b78e715debabc3114d5`
- Feature schema: version 2

The active runtime `source_hashes.sha256` on both DGXs matches these values.
The imported CPE module hashes and Pocket source commit were also captured in
each runtime run's `import_source_hashes.txt`; both DGXs report the same CPE
hashes and Pocket source commit `9c26eb08dcdc4b2bcec88036f0e97f55db676610`.

## Checkpoint progress

At the first recorded readout both arms had complete full-state and lightweight
inference/CPE exports at steps 0, 250 and 500. The early matched dev/host losses
were:

| Step | Arm | Dev total | Dev flow | Host total | Host rows |
|---:|---|---:|---:|---:|---:|
| 500 | C | 0.28778 | 0.28596 | 0.46289 | 10 |
| 500 | B | 0.29097 | 0.28911 | 0.46724 | 10 |
| 4000 | C | 0.27271 | 0.27035 | 0.46959 | 10 |
| 4000 | B | 0.27377 | 0.27143 | 0.47176 | 10 |
| 8000 | C | 0.35357 | 0.34960 | 0.61085 | 10 |
| 8000 | B | 0.35006 | 0.34656 | 0.61652 | 10 |

These are teacher-forced training diagnostics, not acoustic or phonological wins.
Both arms show a common post-2K dev/host deterioration while train loss keeps
falling. This is not sufficient to call 4K the best acoustic checkpoint or 8K
overtrained, and it is not evidence against either representation. The matched
free-running panel and a controlled continuation are the decision gates.

Both primary training jobs completed 8,000 steps successfully. The 8K dev/host
regression is substantial relative to the 2K–4K region, but its common cause is
not yet identified. All milestones, including 8K, remain retained research
checkpoints; no checkpoint is promoted or rejected from teacher-forced loss alone.

## Free-running readouts

The matched 4K readouts completed `PASS` after correcting three compatibility
issues in the existing evaluator: explicit `self_prompt` rows, the imported
CPE path, and the `cpe.*` export prefix. Each arm has 112 records (28 per
condition across two seeds), with the same test-derived prompt subset.

| Arm/checkpoint | true-lang median s / cap | null-lang median s / cap | wrong-lang median s / cap |
|---|---:|---:|---:|
| C / 4K | 7.24 / 0.0% | 6.04 / 0.0% | 5.44 / 7.1% |
| B / 4K | 6.32 / 3.6% | 5.60 / 3.6% | 6.64 / 0.0% |
| C / 8K | 6.84 / 0.0% | 6.64 / 0.0% | 7.08 / 0.0% |
| B / 8K | 8.12 / 7.1% | 6.88 / 10.7% | 5.68 / 3.6% |

These are serving/duration/EOS diagnostics only. They do not establish target
phoneme correctness. The common trajectory changes duration and occasional cap
rates but does not show a uniform EOS collapse; 8K therefore remains a valid
research checkpoint rather than being discarded or promoted.

The additional matched free-running panel (same 15 prompts, two seeds, including
two held-out `rw`/Kinyarwanda rows) is:

| Arm/checkpoint | true-lang median s / cap | null-lang median s / cap | wrong-lang median s / cap |
|---|---:|---:|---:|
| C / 1K | 6.00 / 0.0% | 6.92 / 0.0% | 6.00 / 0.0% |
| B / 1K | 4.56 / 3.6% | 5.56 / 0.0% | 3.44 / 0.0% |
| C / 2K | 7.44 / 0.0% | 8.44 / 0.0% | 8.00 / 0.0% |
| B / 2K | 5.48 / 3.6% | 5.32 / 0.0% | 4.60 / 0.0% |
| C / 6K | 6.04 / 0.0% | 6.56 / 7.1% | 7.20 / 0.0% |
| B / 6K | 7.00 / 0.0% | 7.20 / 3.6% | 6.12 / 0.0% |

For the held-out Kinyarwanda true-language probe, median duration is C:
3.80/4.40/4.12 s and B: 3.48/4.00/4.32 s at 1K/2K/6K; no item hit the
frame cap. These are exploratory serving observations, not a compositional
phonetic success claim.

## Audit and evaluator gates

- The saved history contains 161 sampled train records and 17 dev/host
  evaluations per arm, including train flow/EOS/grad-norm. The original runs
  do not persist effective LR, pass counters or a standalone telemetry stream;
  these are now persisted by trainer commit `7f0119a` (runtime SHA
  `dc0c90df109d93466a0b2960cdbb6d752ec2111597cdc9b887b0e897c18a788b`).
- The original schedule is a 200-step warmup to fixed `1e-5` backbone and
  `5e-4` encoder LR, with no later decay. At 8K, 8,000 updates over 2,528
  rows/batch 8 means 25 complete passes plus 800 rows of the next pass. Train
  loss continues down while both held-out curves rise; this supports testing
  optimization/exposure causes, not attributing the effect to B versus C.
- Train/dev/test have zero overlap in `(language,speaker)` and `(language,filename)`.
  The explicit `self_prompt` route uses separate prompt/target files; source
  intervals are adjacent or disjoint (`target_start >= prompt_s`, target end
  equals source end within 1 ms). No prompt-target overlap was found.
- B and C share the English24L parent, tokenizer, manifests, seeds, exposure,
  conditioning positions and full-joint scope. The CPE contracts differ as
  intended: C has 33 CPE tensors and B 26; inference exports use `model.*` and
  `upb.*`, while the legacy evaluator compatibility export is normalized to
  `cpe.*` by the wrapper without modifying authoritative checkpoints.
- The pinned `facebook/wav2vec2-xlsr-53-espeak-cv-ft` snapshot
  `2c733782da5604684829819a5eb744c193fe9398` scored existing WAVs without
  regeneration. Its real-speech floor is valid only for a subset of languages;
  all reported PER values are exploratory and no target-contrast PASS is
  claimed because the generated records contain no calibrated contrast target.
- STIT was run on derived generated-audio manifests. Audio paths were present,
  but the installed `pocket_tts_phonemic` profile correctly returned HOLD/FAIL
  because generated rows have no word alignments. This is an evaluator-contract
  limitation, not evidence of bad audio; the reports record `audio_missing=0`
  and `unaligned` rows rather than silently dropping them.

## Resumability

The implementation was smoke-tested for exact resume before dispatch: a full
checkpoint at step 2 was reloaded and continued to step 4 with model, UPB state,
optimizer, scheduler, sampler position and RNG state restored. Each overnight
milestone writes the full training state plus separate inference and CPE exports;
the parent checkpoint is never overwritten.

## Interpretation and next step

The existing free-running artifact measures serving behavior, duration and EOS;
the available CTC readout is partial and exploratory. Both controlled LR forks
completed from the immutable 2K full checkpoints with optimizer reset,
backbone LR `2.5e-6`, encoder LR `1.25e-4`, and 4,000 additional steps. They
are not replacements for B/C and did not overwrite the 8K parents.

Current fork identities:

| Arm | Run | Parent checkpoint SHA-256 | Initial fork telemetry |
|---|---|---|---|
| C / DGX1 | `UPB-NATIVE-C-LR-FORK-2K-R1-20261206T040555Z` | `37e26e13e96a22ebda12da9fc9df3d757d3e0ccda7a073189535117c23f65690` | steps 1/50/100 saved; grad norms 0.868/0.898/1.780 |
| B / DGX2 | `UPB-NATIVE-B-LR-FORK-2K-R1-20261206T040631Z` | `e0cbad89d2d97f2e161890753e56cc80d37bd79c4a3a164a425fdcb00203b8fa` | steps 1/50 saved; grad norms 0.870/0.911 |

The new fork trainer preserves the parent identity in `config.json`, writes
complete optimizer/scheduler/RNG/sampler checkpoints, and writes
`train_telemetry.jsonl` with effective LR and exposure. Both DGX GPU processes
were active during continuation; no parent or 8K artifact was overwritten.

## Controlled continuation result

Both LR forks completed 4,000 additional steps. The comparison is aligned at
the same total exposure (2K parent plus 4K fork steps):

| Arm | Parent 2K dev/host | Original 6K dev/host | Reduced-LR fork +4K dev/host |
|---|---:|---:|---:|
| C | 0.27286 / 0.45490 | 0.29582 / 0.51227 | 0.27336 / 0.46494 |
| B | 0.27383 / 0.45595 | 0.29403 / 0.51349 | 0.27467 / 0.47086 |

The reduced-LR fork prevents most of the common 6K held-out deterioration while
keeping both representations close to their 2K baselines. This supports an
optimization/LR or exposure explanation as the leading common cause; it does
not establish representation superiority or an acoustic improvement. Matched
free-running readouts completed for both forks at +2K and +4K. The results are:

| Arm/checkpoint | true-lang median s / cap | null-lang median s / cap | wrong-lang median s / cap |
|---|---:|---:|---:|
| C reduced-LR +2K | 6.60 / 0.0% | 6.56 / 0.0% | 6.96 / 0.0% |
| C reduced-LR +4K | 6.96 / 0.0% | 7.00 / 0.0% | 6.20 / 0.0% |
| B reduced-LR +2K | 4.56 / 0.0% | 5.12 / 3.6% | 4.68 / 3.6% |
| B reduced-LR +4K | 5.92 / 0.0% | 4.60 / 0.0% | 4.16 / 0.0% |

The held-out Kinyarwanda true-language medians were C `3.88/4.40 s` and B
`2.80/3.84 s` at +2K/+4K, with zero cap hits. The reduced-LR fork therefore
does not show a gross free-running EOS/cap failure, but these results remain
serving/duration evidence only: no calibrated target-phone contrast was encoded
in this panel, so no phonological or acoustic capability PASS is claimed.
