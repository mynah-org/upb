# P1 — Phonetic interface migration: READY for integration

Status: implementation complete; pure-Python tests pass on the authoring machine; **no torch code has been
executed yet** (authoring machine runs no model code). First GPU-side step is the CPU test and `--dry-run` below.

## What it tests

Whether Mixed23's acoustic knowledge can be re-keyed from SentencePiece pieces to one token per compact
phonetic segment, without resetting the text table and without losing the original interface.

It is not the B24 residual and not the B30 fresh table: the student reads a *different id sequence*
(mixed original/compact per word), every compact row starts from pretrained rows, and the target is the
frozen pretrained model's backbone output on the same audio.

## Files to integrate

```
fable-experiments/
  upb_iface/ipa.py          segmentation + feature inventory (shared by every script)
  upb_iface/vocab.py        interface contract: segment -> row ids, tied to the tokenizer
  upb_iface/data.py         manifests, same-speaker prompts, holdout split
  upb_iface/metrics.py      edit distance, bootstrap, locality
  upb_iface/torch_core.py   embedding modes, batch/mask contract, losses, checkpoint I/O
  bin/preflight_interface.py   CPU, no torch
  bin/train_interface.py
  bin/generate_free_running.py
  bin/score_recognition.py
  tests/test_pure.py  tests/test_torch_contracts.py
```

Copy the directory as is (scripts add their parent to `sys.path`). Nothing writes outside `--out`.

## Source dependencies (checked against Pocket TTS source at `9e8413e`)

- `training.modules.builders.build_models`, `TrainableTTS.backbone_z`, `TrainableTTS.flow.loss`,
  `flow_lm.conditioner.embed`, `flow_lm.transformer.layers`, `flow_lm.out_eos`, `emb_mean/emb_std`.
- `backbone_z` gathers `z` at each row's own prefix length, so student and teacher outputs are aligned
  frame by frame although their text lengths differ.
- The trainer pads text with id `embed.num_embeddings - 1`; the contract reserves the last row for it.
- Serving: `hybrid.tts.phonemes.batch.PhonemeBatchTTS` (`load`, `voice_latents`, `tokens`, `generate`).
  Its unconditional CFG branch does not call the conditioner, so replacing the table is CFG-safe.
- **Not verified:** that the worker's Pocket checkout (`pocket-delta/src/pocket-tts`) has the same
  signatures. `--dry-run` fails loudly if it does not.

## Prerequisite: a manifest with real speakers

JSONL rows: `filename`, `audio`, `ipa`, `language`, `speaker` (optional `duration`).

The FLEURS microcorpus should not be used. Its `speaker` column is read from the first TSV field, which
in FLEURS is the sentence id. If so, "same-speaker" prompts are the *same sentence read by someone else*:
the prompt leaks the target text. This is **not verified on the data**; the preflight checks it and blocks.
Use rows with real speaker ids (MLS reader ids for it/es; any trained language works).

Suggested size for the first run: 4 trained languages, about 400 train / 80 dev / 60 test rows,
speaker-disjoint splits, at least 2 utterances per speaker, rows ≤ 20 s.

## Commands

```bash
FX=<path>/fable-experiments ; M=${UPB_RESEARCH_ROOT}/hf_v3 ; P=<pocket-tts checkout>

# 0. CPU, minutes
python3 $FX/tests/test_pure.py
python3 $FX/tests/test_torch_contracts.py            # NOT RUN yet: run this first
python3 $FX/bin/preflight_interface.py --tokenizer $M/tokenizer.json --n-bins 4006 \
    --manifest $D/train.jsonl --manifest $D/dev.jsonl --manifest $D/test.jsonl --out $RUN/contract
# exit 0 = PASS. Read preflight_report.json even on PASS: row_sources, native_token_share, token_length.

# 1. GPU dry run (builds everything, checks gradient paths and step-0 parity, two steps, no checkpoint)
python3 $FX/bin/train_interface.py --model-dir $M --pocket-root $P --contract $RUN/contract/interface_contract.json \
    --train-manifest $D/train.jsonl --dev-manifest $D/dev.jsonl --out $RUN/dry --arm dry \
    --embedding pretrained --p-compact 0.5 --steps 2 --dry-run

# 2. Stage A (table only), three matched arms, same data/seed/steps
for ARM in control:0.0 mixed:0.5 compact:1.0; do
  python3 $FX/bin/train_interface.py --model-dir $M --pocket-root $P --contract $RUN/contract/interface_contract.json \
      --train-manifest $D/train.jsonl --dev-manifest $D/dev.jsonl --out $RUN/A_${ARM%%:*} --arm A_${ARM%%:*} \
      --embedding pretrained --p-compact ${ARM##*:} --steps 1000
done

# 3. Stage B (continue the same arms, now with layers 0-3; optimiser is rebuilt and that is logged)
python3 $FX/bin/train_interface.py ... --out $RUN/A_mixed --arm A_mixed --embedding pretrained --p-compact 0.5 \
    --resume $RUN/A_mixed --train-layers 0,1,2,3 --steps 2500

# 4. Free-running, serving defaults (cfg 2.0, eos -1.0 unless you override; the manifest records what ran)
python3 $FX/bin/generate_free_running.py --model-dir $M --pocket-root $P --phoneme-root ${UPB_RESEARCH_ROOT} \
    --manifest $D/test.jsonl --contract $RUN/contract/interface_contract.json \
    --init-checkpoint $RUN/A_mixed/step_000000.safetensors --checkpoint $RUN/A_mixed/step_001000.safetensors \
    --out $RUN/fr_A_mixed_1000
python3 $FX/bin/score_recognition.py --results $RUN/fr_A_mixed_1000/results.json \
    --ctc-model-dir <wav2vec2-xlsr-53-espeak-cv-ft snapshot> --out $RUN/fr_A_mixed_1000/per.json
```

`--path-map OLD=NEW` rewrites audio prefixes explicitly (replaces the `/root/upb-remote` remapping).

## Artifacts

| file | content |
|---|---|
| `interface_contract.json` | segmentation config, every row (id, native or created, init sources), tokenizer fingerprint, digest |
| `preflight_report.json` | character audit, tokenizer normaliser effects, row sources, token lengths, speaker check |
| `progress.jsonl` | `start` (full provenance + contract checks), `train` every 25 steps, `eval` every 250 |
| `step_NNNNNN.safetensors` + `.json` | only the tensors that can change (table, named layers) + provenance |
| `optimizer_last.pt` | for exact continuation |
| `results.json` (generation) | effective decoder config read back from the sampler, records, real-audio references |
| `per.json` | real-speech floor per language, PER per condition and language, paired deltas with intervals |

Evaluation in `progress.jsonl` uses a fixed seed, order and batch composition, so `eval` rows are comparable
across steps and arms. `…/compact` and `…/original` are the student reading compact ids and tokenizer ids.

## Checks the code enforces

- Contract digest, tokenizer fingerprint and base-model hash must match at train, resume and inference.
- At step 0 the expanded table must reproduce the pretrained model on original ids (max |Δz| ≤ 1e-4).
- After one backward pass: every trainable tensor has a gradient, no frozen tensor has one, the teacher
  is untouched, the table receives a non-zero gradient.
- Masks: contiguous valid prefix plus one EOS slot per row. Rows over `--max-seconds` are dropped and
  counted, never cropped.
- A segment without a row raises; it is never encoded another way.

## Reading the result

Primary numbers, per language, from `per.json`:

| quantity | meaning |
|---|---|
| `base_original` PER | reference; if this is high the decoder regime is wrong and nothing else is interpretable |
| `init_compact` PER | zero-training accessibility of compact input (the question B21 could not answer) |
| `student_compact` PER | the migration result |
| `student_original − base_original` | retention of the old interface |
| control arm, same quantities | what training itself does with an unchanged interface |

- **Positive:** `student_compact` within about 0.03 absolute of `base_original`, retention interval includes
  zero, `hit_max_frames_rate` not above the baseline. The knowledge can be re-keyed. Go to P2.
- **Already positive at step 0:** `init_compact` ≈ `base_original`. The interface exists without training;
  P2 can start from the pretrained rows directly.
- **Negative, informative:** teacher-forced `compact` distillation falls well below its step-0 value while
  free-running `student_compact` PER stays high. The gap is teacher-forced versus free-running, not the
  interface: continue with calibration on the model's own rollouts, not with more steps.
- **Negative, informative:** distillation does not fall with layers 0–3 trainable after 2,500 steps. Extend
  to layers 0–7 once before concluding the dictionary is bound to pieces.
- **Invalid:** real-speech floor above threshold (evaluator), step-0 parity failure, control arm degrading
  retention as much as the mixed arm (then the damage comes from training on this data, not from the unit).

## Estimated cost (not measured)

Model plus frozen copy about 2.6 GB of weights in fp32; batch 8 of ≤ 20 s rows with gradients through all
24 layers, estimated under 20 GB. About 0.5–1 s per step, so 1,000 steps in 10–20 minutes per arm, plus
latent caching. Generation: 60 rows × 3 seeds × 4 conditions = 720 utterances.

## Known limitations

- Latents are computed and held in memory per run; suitable for hundreds of rows, not for the full corpus.
  A production-scale run should go through the existing training pipeline with this tokenisation.
- Word-initial segments use the tokenizer's word-start pieces where they exist; otherwise the created row
  starts from the word-internal row. The preflight report lists every such row.
- `stress=separate` adds roughly one token per stressed word. The report gives the length distribution.
- Recognition PER says nothing about naturalness, timing or voice similarity. Listening and the
  existing speaker-similarity checks are still required before promotion.
- Unknown IPA characters block the preflight by design; extend `upb_iface/ipa.py` rather than bypassing.
