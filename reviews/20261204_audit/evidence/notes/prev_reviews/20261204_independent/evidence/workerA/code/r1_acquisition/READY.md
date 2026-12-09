# R1 — Acquisition with adequate capacity, real speech and matched controls: WORKER READY

Status: **CPU preflight PASS on the real model** (worker B, CPU only, 2 optimiser steps per arm; details in
"Preflight evidence"). **CUDA: NOT VERIFIED** — nothing here has run on a GPU. No training result exists yet.

## Question

Can the model *acquire or sharpen* a configurable phonetic capability from real speech when it is given
adequate capacity (rank-16 LoRA on every backbone layer plus the phonetic table), without paying for it in
preservation — and is any gain due to the target data rather than to training itself or to the table alone?

Earlier acquisition arms cannot answer this: they trained a few full layers with CFG dropout 0 (the
unconditional branch that serving uses at cfg 2.0 was moved but never supervised — a HYPOTHESIS for the
preservation damage, not verified), and were scored with all languages voided by one invalid language.

## Arms (same plan, rows, seed, steps, batch composition, loss)

| arm | trainables | data | answers |
|---|---|---|---|
| `lora` | rank-16 LoRA on `in_proj`, `out_proj`, `linear1`, `linear2` of all 24 layers (6.29 M) + text table (4.10 M) | target/twin + replay | the treatment |
| `replay_only` | identical | replay only | what training with this recipe does by itself |
| `table_only` | text table only, backbone frozen | target/twin + replay | whether the backbone is needed at all |

Loss is the base recipe and nothing else: flow (LSD) + 0.1 x EOS with the upstream weighting (valid frames
plus the first invalid one), text and voice dropout 0.2. `--w-preserve` exists and is **off**; preservation
is measured, not imposed, so the first result is not confounded by an auxiliary loss.

## Selecting the target (no trainer change)

The capability is the spec JSON given to the planner (`examples/r1_spec_es_trill.json` is only an example):
`target`, `twin` (the symbol it must stay distinct from), `languages` (where it is trained),
`transfer_languages` (held out of training entirely, evaluated), optional `donors`.

Choose it from R0 with this rule, otherwise the run cannot be positive:
1. the contrast is usable for the recogniser in that language (`contrast_usable: true`, i.e. real speech is
   scored correctly — R0 showed it is blind to the Spanish tap and to Italian length), **and**
2. the `base` model is measurably below real speech on it.

R0 found no segmental deficit of the base model in es/it/nl/pt except Dutch /r/. If no target satisfies both
points, do not run R1 on these languages: the valid options are a sound of a language outside the training
mix, or stopping here with "nothing to acquire in the measured inventory".

## Commands

```bash
FX=<staging>/fable-experiments; M=<model dir hf_v3>; P=<pocket-tts checkout>; R=<phoneme root>
D=<MLS manifests>; RUN=<new empty dir>; CTC=<wav2vec2-xlsr-53-espeak-cv-ft snapshot>

# 0. plan (CPU, seconds). Exit 0 = PASS. The planner refuses manifests that share a reader between
#    training and evaluation, and removes novel words and transfer languages from training.
#    (Staged MLS manifests: 102 training readers, 45 evaluation readers, 0 shared — verified.)
python3 $FX/p4_acquisition/plan_acquisition.py --spec spec.json --train-manifest $D/train.jsonl \
    --eval-manifest $D/eval.jsonl --out $RUN/plan.json

# 1. device smoke (GPU, ~1 min): 2 steps + restoration self-test. Must print "status": "DRY_RUN_OK" and
#    restoration "PASS".
python3 $FX/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $RUN/plan.json \
    --train-manifest $D/train.jsonl --arm lora --dry-run --out $RUN/dry_lora

# 2. three arms, one after the other, same seed
for arm in lora replay_only table_only; do
python3 $FX/r1_acquisition/train_r1.py --model-dir $M --pocket-root $P --plan $RUN/plan.json \
    --train-manifest $D/train.jsonl --arm $arm --steps 5000 --out $RUN/$arm
done        # interrupted: add  --resume $RUN/$arm  --out $RUN/${arm}_r  (never the same directory)

# 3. serving-regime generation (PhonemeBatchTTS, cfg 2.0, eos -1.0, temp 0.3), 3 seeds, paired items
python3 $FX/p4_acquisition/generate_acquisition.py --model-dir $M --pocket-root $P --phoneme-root $R \
    --plan $RUN/plan.json --eval-manifest $D/eval.jsonl --n-bins 4006 --max-items 48 \
    --seed 11 --seed 12 --seed 13 --out $RUN/gen \
    --delta lora=$RUN/lora/delta_005000.safetensors \
    --delta replay_only=$RUN/replay_only/delta_005000.safetensors \
    --delta table_only=$RUN/table_only/delta_005000.safetensors

# 4. measurement
python3 $FX/bin/score_recognition.py --results $RUN/gen/results.json --ctc-model-dir $CTC \
    --reference-model base --out $RUN/gen/per.json
python3 $FX/bin/reaggregate_recognition.py --per $RUN/gen/per.json --reference-model base \
    --out $RUN/gen/recognition.json
python3 $FX/bin/phone_competence.py --per $RUN/gen/per.json --results $RUN/gen/results.json \
    --ctc-model-dir $CTC --out $RUN/gen/phone_competence.json
python3 $FX/r1_acquisition/preservation.py --results $RUN/gen/results.json --out $RUN/gen/preservation.json
```

Checkpoints: `delta_<step>.safetensors` is the merged delta (1.2 GB each for the LoRA arms; 5 per arm at the
default `--ckpt-every 1000`, about 13 GB for the run — raise `--ckpt-every` if disk is short),
`factors_last.safetensors` (42 MB) + `optimizer_last.pt` are what `--resume` reads. Serving overhead after
merging: zero.

## What is evaluated, and where

All evaluation rows come from readers absent from training.

| role | tests |
|---|---|
| `eval_seen_word` | target in words seen in training, new speakers (held-out speaker) |
| `eval_novel_word` | target in words removed from training (lexical generalisation) |
| `eval_twin` | the twin must not turn into the target (over-generalisation) |
| `eval_transfer_target` | target in a language never trained (cross-language transfer) |
| `eval_replay` | untouched languages (preservation) |

Independent preservation, not based on the recogniser (`preservation.json`): duration in frames, rate of
hitting the frame cap, speaker similarity to a real recording of the same reader against an other-reader
null, level. Recogniser-based: PER per language against its real-speech floor.

## Reading the result (decide before looking)

Primary: paired difference `lora − replay_only` in `target_realised_rate` on `eval_novel_word`, bootstrap
interval excluding 0.

| outcome | condition | conclusion |
|---|---|---|
| POSITIVE | primary > 0, and `lora − base` PER on `eval_replay` and `eval_twin` within ±0.02, cap rate and speaker similarity unchanged | acquisition works at this capacity; next: rank sweep, second target |
| TABLE SUFFICES | `table_only` matches `lora` on the primary | the backbone is not needed; cheaper path |
| TRAINING EFFECT | `replay_only` matches `lora` | the gain is not the target data |
| NEGATIVE | primary ≈ 0 with `flow_target_rows` falling in `progress.jsonl` | fits the training audio, does not generalise |
| NOT LEARNED | `flow_target_rows` flat | optimisation, not capacity: check lr before concluding |
| DAMAGE | `eval_replay` PER +0.05 or more, or cap rate up, in `lora` **and** `replay_only` | the recipe hurts by itself (then compare with `--cfg-dropout 0` to test the hypothesis above) |

INCONCLUSIVE, not negative, if `eval_novel_word` has fewer than 40 items or the contrast is not usable.

## Known limits

- **Power.** The staged MLS manifests (1087 train / 480 eval rows) give only 10 novel-word and 14 seen-word
  evaluation items for the Spanish-trill example. Regenerate the manifests with at least 400 rows per
  language and readers kept disjoint before the real run; the planner audit prints the counts.
- The transfer language of the example (nl) had an invalid recogniser floor in earlier scoring; a transfer
  claim needs a transfer language with `language_valid: true`.
- Step time on GPU is NOT MEASURED (CPU, batch 2: 13 s/step).
- One seed of training per arm. A positive result needs a second training seed before it is called validated.

## Preflight evidence (worker B, CPU, real model, 2026-11-30)

| check | result |
|---|---|
| step-0 parity, LoRA-wrapped vs frozen model (all arms) | max abs dz 0.0 |
| merged delta applied to a fresh frozen copy reproduces the trained model | 4.6e-6 (`lora`), 5.1e-6 (`replay_only`), 0.0 (`table_only`); gate 1e-3 |
| reloaded LoRA factors reproduce the trained model | 0.0 (gate 1e-5) |
| trained model differs from frozen (training has an effect) | 8.5e-5 / 4.5e-4 / 2.4e-6 after 2 steps |
| `--resume` continues from step 2 to 4, starting from the saved state | step-0 distance to frozen 8.48e-5 = the value saved at step 2 |
| the three deltas load in the serving-regime generator; scoring, re-aggregation, preservation run | rc 0, 20 cells, outputs inspected |

Not covered by the preflight: learning (2 steps), CUDA, the paired statistics (1 item per cell).
