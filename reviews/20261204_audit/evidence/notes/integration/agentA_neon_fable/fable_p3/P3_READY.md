# P3 — Capability access on the pretrained backbone: READY for integration

Two inference-only experiments for the second worker. They need no trained artifact from P1/P2 and share
the manifest and the contrast file. Pure-Python parts are tested; torch code has not been executed.

Why these two: every UPB generated-speech result so far depends on an external evaluator of generated
audio. P3a needs none (it scores real audio under two transcripts). P3b intervenes at the one place the
serving sampler already combines branches, so it tests access to a capability without training anything.
Both avoid what was invalidated before: no forced alignment, no CTC occupancy, no isolated-phone strings,
no frame-indexed plan.

Contrast file: `examples/contrasts.json` (edit to the languages in the manifest). Each entry is a pair of
segments; one entry must be marked `"control": true`.

## P3a — Teacher-forced counterfactual conditioning (`bin/tf_counterfactual.py`)

Question: on real speech, does the model treat symbols A and B as different sounds, where in the
utterance, and is that the same in every language?

```bash
python3 $FX/bin/tf_counterfactual.py --model-dir $M --pocket-root $P --manifest $D/test.jsonl \
    --contrasts $FX/examples/contrasts.json --out $RUN/p3a/results.json
```

Per item: the frame profile of `|z_true − z_edit|²`, its concentration in the best 480 ms window against
the flat-profile chance, and the paired LSD loss difference `loss(edit) − loss(true)` with identical noise
and time draws. Each contrast runs in both directions (utterances containing A, utterances containing B).

| pattern (speaker-level sign test) | reading |
|---|---|
| control contrast not clearly positive and local | INVALID run (script exits 3) |
| positive in both directions | A and B are read as different sounds: the capability is present and addressable in this language |
| near zero in both | the symbols are read alike: either a label collapse or missing knowledge; P3b's relabel arm separates the two |
| positive one way, negative the other | a bias to one symbol regardless of audio: the symbol conflict, measured |
| `it_single_r_as_tap` favours `ɾ` on Italian audio labelled `r` | the Italian label is phonetically the Spanish tap: direct evidence for a per-language phone table |
| locality share near chance | the distinction is not local in the backbone state; attention-based localisation will not work for it |

Dependencies: `build_models`, `TrainableTTS.backbone_z`, `flow.loss` (same as P1).
Estimated cost (not measured): two backbone passes and 16 head evaluations per item; a few minutes for
several hundred items.

## P3b — Contrastive guidance and relabelling (`bin/contrastive_guidance.py`)

Question: can a contrast that is weak in normal decoding be selected by guidance against its minimal-pair
twin, and does it appear when the same sound is requested under another symbol?

```bash
python3 $FX/bin/contrastive_guidance.py --model-dir $M --pocket-root $P --phoneme-root ${UPB_RESEARCH_ROOT} \
    --manifest $D/test.jsonl --contrasts $FX/examples/contrasts.json --n-bins 4006 --out $RUN/p3b
python3 $FX/bin/score_recognition.py --results $RUN/p3b/results.json --reference-condition plain \
    --ctc-model-dir <wav2vec2-xlsr-53-espeak-cv-ft snapshot> --out $RUN/p3b/per.json
```

Conditions per item and seed: `plain`, `twin_g0.5/1/2`, `control_g2` (guidance against an unrelated edit),
`relabel:<name>`. The scorer reports, per condition and language: PER, `target_realised_rate` (the phone
recognised at the edited position is the wanted one), `target_avoid_rate` (it is the twin's), paired PER
deltas against `plain`, and the real-speech floor.

The sampler recomputes the whole sequence at every frame through the trainer's non-streaming forward.
`--parity 2` (default) first compares it with `PhonemeBatchTTS.latents` at gamma = 0 on two items and aborts
if the latents differ by more than `--parity-tol` or the lengths differ. **Parity is not claimed until that
check has passed on the worker.** If it fails, the likely causes are the end-of-speech rule
(`RowEnds`, which I did not read) or positional handling of the streaming state; the failure file says which.

| outcome | reading |
|---|---|
| `twin` raises `target_realised_rate` over `plain`; `control` does not; PER and `hit_max_frames` unchanged | the capability is present and selectable. Use the guided rollouts as targets for the small on-policy distillation already in the plan |
| `twin` and `control` both change the target | unspecific perturbation, not selection |
| `relabel:geminate_spelling` gives the trill in Spanish where the native label does not | the defect is the label; fix it in the frontend table, no training |
| nothing moves and P3a is also flat for that contrast | not acquired: this contrast needs data exposure, not an interface |
| nothing moves but P3a is positive | known when reading, not produced when generating: a free-running problem, the case for rollout-based calibration |
| real-speech floor invalid for the contrast | the recogniser cannot hear it; confirm by listening, do not report rates |

Each record also carries `trace` (`|z_c − z_twin|²` per generated frame) and its window concentration:
a model-internal localiser in generated time that needs no recogniser. Compare its concentration with
P3a's on the same contrast before relying on it.

Estimated cost (not measured): 3–4 sequence forwards per frame without caching; roughly 10–30 s per
utterance. Default plan: 8 contrasts × 16 items × about 6 conditions × 2 seeds ≈ 1,500 utterances, a few
hours. Reduce `--max-items` for a first pass.

## Limitations

- P3a is teacher-forced: it shows what the model distinguishes when reading, not what it says.
- The loss difference uses the one-step LSD objective as a likelihood surrogate; treat its sign and
  consistency across speakers as the evidence, not its magnitude.
- P3b rates depend on one recogniser. Any positive needs a short blind listening confirmation.
- Edits are by segment with stress as its own token; a contrast that changes syllabification is not modelled.
- Items within a speaker are not independent; both scripts report speaker-level statistics for that reason.
