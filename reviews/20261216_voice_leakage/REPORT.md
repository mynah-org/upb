# Speaker-leakage instrument activated on the voice-invariance artifacts (F6) — 2026-12-16

Question (docs/SUPERVISED_TRACK.md §27.1 F6; docs/RESEARCH_TOOLS.md §24): on the first
voice-invariance panel (`reviews/20261215_research/VOICE_INVARIANCE_FIRST_20261216.md`:
40 French targets × donor / unseen-speaker / parent prompt conditions, BAL-11@1000 EMA,
`VI-BAL1000-EMA/gen_voiceinv2`, 120 generated wavs), is each generation closer to its
**prompt** voice than to any **donor-pool** voice? A PER prompt gap alone cannot say:
a model that ignores the prompt and snaps back to a donor voice passes PER while
covertly switching voice. Instrument: `experiments/prosody/speaker_leakage.py`
(schema `upb-speaker-leakage/1`), deployed to dgx2 `~/upb/experiments/prosody/` by scp,
SHA-256 `f0875c9875e7bc0d001f1e4596f404b544e3771bb59a6522ccdfef2032b1` — identical to the
local file (verified both sides). All worker runs below are CPU via
`$UPB_STAGE/cpu.sh` (after `cd ~/upb && . standalone/env.sh`); no GPU job, no queue change.
Evidence class: **MEASURED, descriptive** (embedder calibrated on real speech, see limits).

## Embedder used: builtin RawNet3 (documented default) — with an environment caveat

Identity: `rawnet3:espnet/voxcelebs12_rawnet3@153240190990fb4120e0aceafaa3ef57773f830d`
(192-dim; VERSA `speaker_model_setup`, 16 kHz linear-interp resample; tool's
`--embedder builtin:rawnet3`). Measured environment behaviour on dgx2:

- Plain `$UPB_STAGE/cpu.sh` python (mynah-s2s `.venv-v2`): **fails** —
  `ImportError: speaker requires espnet` inside `speaker_model_setup` (no espnet/versa
  in that interpreter; torch 2.10/transformers/soundfile present).
- With `PYTHONPATH="$HOME/frankenstein-lab/phon/versa_proto/src/versa:$HOME/frankenstein-lab/phon/versa_proto/venv/lib/python3.12/site-packages"`
  prepended (VERSA 1.1.0 checkout + its venv's espnet 202611/torch 2.11.0+cpu):
  **works** — probe on 3 wavs OK, full embed 756 rows in 253 s (~0.3 s/file).
  The interpreter remains the cpu.sh one; this PYTHONPATH augmentation is part of the
  recorded command, and the cross-environment library mixing (mynah venv binary + versa-venv libraries)
  is a stated limitation of this activation, mitigated by the calibration below passing
  on real speech and by `prompt_self_sim_other` sanity (below). (An import-only check
  under `$UPB_PY` showed identical library versions; no audio/model job ran outside cpu.sh.)
- The XLSR-53 L12 substitute embedder was therefore **not needed and not used**.
  It remains the documented fallback if the VERSA env disappears.

Embeddings were computed once (`embed_manifest.py`, validates with the tool's own
`validate_rows` before writing; `path` dropped from the embeddings file, keys link to
`manifest.jsonl`; values rounded to 6 dp in the file the tool actually read):
`embeddings.jsonl` sha256 `92c9c8da34d91f0cb6cbb05852d94fea57b74269c2a03117363e63ce39fd57aa`
(756 rows; matches the worker-side summary hash).

## Manifest (build_manifest.py, fail-closed, deterministic)

120 generated rows (filename-derived `upb_true_cfg2__<panel filename>__s11.wav`,
cross-checked both ways against the wav dir; condition from panel
`prompt_condition` validated against the `__pp_` suffix; `target_speaker` = panel
speaker; `item` = original target filename) + 636 real rows (114 prompt rows —
37 donor / 37 unseen / 40 parent unique prompt paths — and 522 references; 92 speakers):

- **Donor competitors** (pool=donor): every `pool_donor` utterance (36 fr speakers,
  incl. all target speakers) + the 40 target-row originals. The tool excludes the
  prompt speaker identity per item. 387 donor-tagged real rows total.
- **Controls** (same-speaker other utterances): donor prompt speakers are covered by
  the full donor-pool inclusion; unseen prompt speakers got up to 4 `pool_unseen`
  utterances each (92 rows, pool=other); parent prompt speakers up to 4
  `pool_parent_it` utterances each (80 rows, pool=parent).
- **Pool tagging decision**: unseen-pool rows are `pool=other`, i.e. prompt/control
  only, not donor competitors — unseen speakers are outside the target speakers'
  original donor pool, which is the F6 competitor definition. Parent rows are
  `pool=parent` (never competitors).
- **Same-source twin exclusion (found during build)**: r9pool7 parent prompts are
  prompt-segments of a source recording whose target-segment twin sits in
  `pool_parent_it` under the same filename. 40 such twin candidates were excluded
  from controls (same recording ≠ another utterance), preferring independent
  (e.g. MLS flac) utterances. Consequence: the 13 `it-utt-<hash>` FLEURS-derived
  parent prompts have **no** independent control (their only pool row is the twin).

Control coverage (tool definition, ≥1 other utterance of the prompt speaker):
donor 40/40 = 1.000, unseen_speaker 40/40 = 1.000, **parent 27/40 = 0.675**.

## Calibration (STIT `pair_cell` on real rows; both languages pass)

`calibrate.py` reuses `stit.calibration.pair_cell` (canonical STIT src on dgx2,
`calibration.py` sha256 `26174ef83b0b8d6fe6eaaef9a5033b8dc3922bb14dcdf5a63dec2d46e517f0f1`)
on cosines of the non-generated rows, grouped by speaker language; pairs
stride-subsampled deterministically (same ≤2000, different ≤4000):

| lang | AUC | EER thr | same pairs (all) | diff pairs (all) | speakers | real rows |
|---|---:|---:|---:|---:|---:|---:|
| fr | **0.9984** | 0.0096 | 2000 (2207) | 4000 (130663) | 59 | 516 |
| it | **0.9939** | 0.0255 | 236 (236) | 4000 (6904) | 33 | 120 |

Both pass the tool's gate (AUC ≥ 0.90, ≥30 pairs/kind). The tool was run three ways on
the same embeddings (margin 0.05, max-leakage-fraction 0.25): no calibration
(`DESCRIPTIVE_UNCALIBRATED`), fr cell, it cell. **Verdicts are identical in all three
runs** (a passed cell changes only the evidence label, per the tool's rule); exit code 1
(parent MIXED) in every run. Margin sensitivity at 0.02 and 0.10 (fr cell) also leaves
all three verdicts unchanged. The 0.05 margin stays a pre-registered placeholder:
the EER thresholds above are similarity thresholds, *not* gap margins, and are not
used as one.

## Results per condition (margin 0.05; identical under fr/it/descriptive runs)

| condition | verdict | gap median | gap mean | sim_prompt median | sim_donor-best median | leakage items | coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| donor | **NO_LEAKAGE_DETECTED** | +0.1392 | +0.1419 | 0.6519 | 0.4973 | 4/40 (0.10) | 1.000 |
| unseen_speaker | **NO_LEAKAGE_DETECTED** | +0.1404 | +0.1687 | 0.6372 | 0.4654 | 2/40 (0.05) | 1.000 |
| parent | **MIXED_OR_AMBIGUOUS** | +0.0383 | +0.0323 | 0.4413 | 0.4100 | 11/40 (0.275) | 0.675 |

Item counts — donor: 34 faithful / 4 leakage / 2 ambiguous. unseen: 33 / 2 / 5.
parent: 19 / 11 / 10. Embedder sanity (`prompt_self_sim_other`, prompt wav vs speaker's
other real utterances): donor 0.865, unseen 0.842, parent 0.696 (means) — real
same-speaker sims are high, so the embedder discriminates on this real speech;
generated sims (0.64–0.65 fr) sit below real same-speaker sims, i.e. a
generated-vs-real domain gap exists but does not erase the fr-condition gaps.

Item-level reading (from `report_descriptive.json` items):

- **No snap-back to the target's own voice**: `gap_target` (prompt − target-speaker
  centroid) median +0.491 (donor), +0.484 (unseen), +0.353 (parent); the donor-best
  speaker equals the target speaker in 0/40 donor, 0/40 unseen, 1/40 parent items.
  Donor-best speakers are spread over 16–18 other fr speakers per condition.
- **Paired gaps** (common items, 40): unseen−donor median −0.0117 (mean +0.0267);
  parent−donor median −0.0823, driven by sim_prompt dropping (paired median −0.194).
- **Parent weakness is concentrated in the FLEURS-derived prompts**: numeric-speaker
  (MLS/r9) parent items with controls (27): median gap +0.0644, sim_prompt median
  0.496, 14 faithful / 6 leakage / 7 ambiguous. `it-utt` items without independent
  controls (13): median gap −0.0039, sim_prompt median 0.362, 5 / 5 / 3. Prompt source
  corpus/channel is confounded with the cross-language manipulation for these items.
- Generations track the specific prompt recording at least as much as other utterances
  of the prompt speaker (sim_prompt_wav − sim_prompt_other_mean median +0.024 donor,
  +0.053 unseen, +0.012 parent-with-controls) — the prompt is being used, not ignored,
  in the fr conditions.

## Does the earlier descriptive readout survive?

- **unseen ≈ donor (+0.0066 PER): SURVIVES the leakage check.** Both conditions read
  NO_LEAKAGE_DETECTED at essentially identical median gaps (+0.140 vs +0.139) with
  leakage fractions 0.05/0.10, calibrated embedder, full control coverage. Within-language
  speaker novelty shows neither a PER cost nor covert donor-voice switching on this panel.
  This is the first condition-level support for quoting within-language voice invariance
  (descriptive, one checkpoint/panel/seed — not a promotion claim).
- **Parent cross-language collapse (+0.1754 PER): NOT wholesale covert donor switching,
  and NOT voice-faithful either.** The condition is MIXED_OR_AMBIGUOUS, not
  LEAKAGE_SUSPECTED: the median gap is still positive (+0.038, inside the 0.05 margin),
  generations are not pulled to the target speaker specifically, and sim to the best
  donor voice also falls (0.41 vs 0.50) — generations under it prompts are simply much
  less similar to *every* reference voice, with 11/40 items individually
  leakage-suspected. The collapse is therefore not explained by snap-back to a donor
  voice; it is consistent with weak/ambiguous voice uptake under cross-language (and,
  for 13 items, cross-corpus FLEURS) prompts. Neither "parent prompts work" nor
  "the model covertly switches voice" is quotable for the parent condition.

## Limits (what this does not establish)

1. Calibration is on **real** fr/it read speech (within-language pairs). It does not
   calibrate the generated-vs-real domain gap, nor the cross-language pair geometry
   (fr generation vs it prompt) used in the parent condition — the parent verdict's
   evidence is weaker than the fr conditions' despite both cells passing.
2. Margin 0.05 is a pre-registered placeholder on a cosine *difference*; verdicts are
   unchanged at 0.02/0.10 on this panel, but the margin is not an EER-derived constant.
3. Parent controls: 13/40 items have no independent same-speaker control (coverage
   0.675); remaining parent controls include r9pool7-derived segments of other
   recordings (same pipeline/channel family as the prompts).
4. RawNet3 (VoxCeleb English celebrity speech) under a PYTHONPATH-augmented cpu.sh
   interpreter (versa-venv libraries); embeddings are rounded to 6 dp in the file read.
   Geometry ≠ perception — no listening was done.
5. One checkpoint (BAL-11@1000 EMA), one panel, seed 11. No reciprocal (it targets ×
   fr prompts) condition exists yet; no claim about other checkpoints/languages.

## Files (this directory; worker originals in `~/upb-runtime/voice_leakage_20261216/`)

- `REPORT.md` (this file); `build_manifest.py`, `embed_manifest.py`, `calibrate.py`.
- `manifest.jsonl` (756 rows, sha256 `f4aa29b9cef137510571629817a1e6b9a8171711e5d8b526428178a1681694c7`)
  + `manifest.jsonl.summary.json`; `embeddings.jsonl` (756×192, sha256 above) +
  `embeddings.jsonl.summary.json`.
- `calibration_fr.json` / `calibration_it.json` (+ `*_paircell.json` full STIT cells).
- `report_descriptive.json` (sha256 `b86237b6c6bea4bf6e68603ff12def6e68edfbb7fbc01df1426d0804bebe616c`),
  `report_fr.json`, `report_it.json`, `report_fr_m002.json`, `report_fr_m010.json`
  (tool exit 1 each: parent MIXED_OR_AMBIGUOUS; all other conditions identical across runs).

Reproduction (worker):
```
cd ~/upb && . standalone/env.sh
$UPB_STAGE/cpu.sh build_manifest.py --panel ~/upb-runtime/readout-input-r0r5/voiceinv/panel.jsonl \
  --pool-donor ~/upb-runtime/readout-input-r0r5/voiceinv/pool_donor.jsonl \
  --pool-unseen ~/upb-runtime/readout-input-r0r5/voiceinv/pool_unseen.jsonl \
  --pool-parent ~/upb-runtime/readout-input-r0r5/voiceinv/pool_parent_it.jsonl \
  --gen-dir ~/upb-runtime/exp/nc1/VI-BAL1000-EMA/gen_voiceinv2/wav --out manifest.jsonl
PYTHONPATH="$HOME/frankenstein-lab/phon/versa_proto/src/versa:$HOME/frankenstein-lab/phon/versa_proto/venv/lib/python3.12/site-packages" \
  $UPB_STAGE/cpu.sh embed_manifest.py --manifest manifest.jsonl --out embeddings.jsonl
$UPB_STAGE/cpu.sh calibrate.py --embeddings embeddings.jsonl --out-prefix calibration
$UPB_STAGE/cpu.sh ~/upb/experiments/prosody/speaker_leakage.py --embeddings embeddings.jsonl \
  --calibration calibration_fr.json --margin 0.05 --out report_fr.json   # exit 1 expected
```

**Not verified**: perceptual voice identity (no listening), reciprocal cross-language
condition, any other checkpoint/seed/language, GPU conclusions (none needed — CPU-only
activation, ~0 GPU-h), and the parent condition beyond this panel's confounded prompts.
