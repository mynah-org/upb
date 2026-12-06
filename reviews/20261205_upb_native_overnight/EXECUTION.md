# UPB-native overnight execution record

Status: RUNNING (started 2026-12-05 UTC)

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
The 4K readout is modestly better for C but both arms show a post-2K plateau and
host/EOS regression; the queued free-running comparison is therefore the
decision gate for extension.

Both primary training jobs completed 8,000 steps successfully. The 8K dev/host
regression is substantial relative to the 4K readout, so 4K is the current
candidate milestone and 8K is retained as a negative/overtraining comparison,
not a promoted checkpoint.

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
phoneme correctness; a calibrated STIT recognizer readout remains required.
The 8K result supports retaining 4K over 8K for the next acoustic comparison.

## Resumability

The implementation was smoke-tested for exact resume before dispatch: a full
checkpoint at step 2 was reloaded and continued to step 4 with model, UPB state,
optimizer, scheduler, sampler position and RNG state restored. Each overnight
milestone writes the full training state plus separate inference and CPE exports;
the parent checkpoint is never overwritten.

## Interpretation and next step

The 4K readout is the current comparison point. The 8K readout is retained as
negative evidence about extending this recipe, not discarded. No target-phone
recognition or calibrated phonological PASS is claimed yet; the existing
free-running artifact measures serving behavior, duration and EOS. The next
scientifically useful step is a calibrated STIT/real-speech contrast readout on
the retained 4K C/B audio, followed by a new recipe only if that gate supports
it.
