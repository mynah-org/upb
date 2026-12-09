# Preregistration: matched G2P micro-training (label source of the nine African languages)

Written 2026-12-04, before any training or evaluation of the arms. Harness (worker B):
`~/fable-upb-staging/regression/g2p_microtrain/` (README there). Changes to this file after the first GPU job starts
are appended as dated amendments, never edited in place.

## Question

Does relabelling zu xh sn yo ha lg rw sw am with the v2 frontend (`labs/phoneme_tts/g2p/v2`, branch
`g2p-tables-relabel`) keep or improve intelligibility of a Mixed23 continuation, compared with the same continuation
on the original labels? It is a check that the new labels are learnable and not harmful at a small budget; it is
not a claim that a phonetic contrast is realised (no calibrated instrument exists for the changed contrasts).

## Design (identical in both arms except the labels)

- Parent: Mixed23 arm N at 14250 (`pilot_xhsn/arms/N/milestones/checkpoint_00014250.pt`, sha256 55a375b3…,
  raw + EMA + AdamW sidecar acd69887…), the lineage of the released `v3-mixed23-n-14250`.
- Trainer: africa-tts b4508ae via `train_segments.sh` of code snapshot `code-px-28a5f93`, under `data_gate.py run`,
  E4 EOS supervision on, `resume_check` with each arm's `PLAN.json`.
- Budget: 2000 steps, batch 32 (64,000 samples per arm), 14250 → 15000 → 15500 at lr 2e-4, → 16000 → 16250 at 5e-5;
  seed 42; fixed endpoint 16250, no checkpoint selection; raw weights primary.
  ESTIMATE 50 min GPU per arm (MEASURED 1.29 s/step on this host, mx23-T-Nr).
- Data: arm N's mix (`pilot_xhsn/data_N`, weights and lines unchanged), African share 72 % of samples (data gate
  exposure of arm N: am .027 ha .046 lg .085 rw .094 sn .151 sw .107 xh .152 yo .035 zu .025 per sample).
  - OLD = the original labels; NEW = the same rows relabelled by `relabel_v2.py` with the v2 frontend of one
    code snapshot (commit recorded in the manifest REPORT.json and in NEW's FRONTEND.json).
  - One exclusion list for both arms (see preflight); every other row, field, path, timestamp and latent identical
    (`twin_check.py`: rows of other languages byte-identical, only `transcript` / `words[].word` differ).
  - Validation: arm N's 192 balanced rows, each arm in its own labels.
- Matched order: the loader's replay of the first segment must be identical in both arms (same per-utterance sample
  counts; `prep_arms.sh`).
- Known, accepted differences that are part of "the label source": sw and am move from espeak-ng (with word stress)
  to rule tables (no stress); the relabelled text uses 33 tokenizer rows the released weights never trained (mostly
  Swahili whole-word pieces). Both are reported in the readout.

## Preflight conditions (all must PASS on BOTH arms before the first GPU job; CPU only)

1. **PIPE1 boundaries and denominators.** Word boundaries resolved before the G2P (`ipa_words.split_token_v2`):
   punctuation inside a token separates words (a/b → a, b), quotes are stripped as quotes (a single-quote pair is a
   pair; Hausa `'y` stays the letter), U+02BC inside a word is an apostrophe. Numerals: expanded only where a
   permissive, verified expander exists (CLDR spellout, `source: cldr`: Swahili); otherwise the word is `numeral` and
   the row is routed out. Every word ID (the tokens the aligner saw) keeps its ID and gets an outcome (ok / split /
   expanded / numeral / empty / invalid); `REPORT.json` counts every outcome per language against the same
   denominator, and excluded rows / lines per reason. Nothing is dropped silently.
2. **PIPE2 comparison parity.** `rule_g2p` compare / agreement / word_pairs read words through the production
   `RuleG2P` path (pre-rules, rewrites, cleaning); `word_pairs` counts the entries it cannot compare. Test:
   `test_compare_path_reads_words_like_production_pipe2` (every table, v1 and v2).
3. **UP2 feature version pinned.** UPB segmentation and vectorisation with `feature_version=2` in the relabel and in
   every check; the holdout helper passes `cfg.feature_version` to `segment_feature_vector` (harness copy
   `tools/upb_phonetics.py`, the source copy unchanged; diff recorded). The vector dimension is **87 at runtime**
   (`FEATURE_DIM`, asserted by `relabel_v2.py`; the module's "69-D" text is historical).
4. **UP3 IPA structure.** `ipa_structure.problems` on every word of the NEW labels and of the OLD labels (stress
   ignored): baseless modifiers / length / tone, tie bars not between two bases, v2 click prefixes without a click,
   an ejective mark on a vowel, foreign characters, empty output. A row failing in either arm is excluded from both
   and counted.
5. UPB v2 unknown characters in the NEW labels = 0 (rows with one are excluded from both and counted); feature-v2
   collision audit over the distinct NEW segments = no collision.
6. Serving parity: the v2 serving frontend (`PhonemeFrontend`, `g2p_tables: v2`) reproduces ≥ 99.9 % of the NEW
   utterances of each language (residual listed); same for the evaluation IPA (`eval_ipa_map.py`: 0 mismatches).
7. Per-word ambiguity flags (`flags.py` of the v2 packs): counted per language; rows with a flag that a
   feature-targeted cell uses are excluded from both arms; other flags recorded only. (No targeted cell is
   calibrated for this run, see below, so flags are recorded unless the coordinator names a cell.)
8. `data_gate.py check` PASS + `verify` on each arm's exact config; `resume_check parent` / `pre`; `e4_checks`;
   STIT `preflight` (no FAIL / HOLD); `heldout_check` PASS (no evaluation sentence or prompt recording in training;
   speaker disjointness NOT VERIFIED: FLEURS has no speaker ids).
9. Agreement of NEW with the old labels is reported per language as a measurement, never as a target.

## Evaluation (both arms at 16250, plus the parent as BASE)

- Texts: the pilot's frozen E0_inputs_v2 (held-out FLEURS): 24 sentences per AFR7 language (clone voices), 32 per
  xh / sn (native release prompts), 20 per EU language (native + clone). Seeds 5 and 6 for the African cells,
  seed 5 for EU. BASE: the existing `E/N` evaluation (seed 5) plus a seed-6 run (`g2pmt-E-BASE6`).
- Generation: unchanged `fleurs_eval say` (frontend 2, keep stress, batch 8); NEW's African IPA from its labelling
  path (`eval_ipa_map.py` + `say_ipa_override.py`, which refuses unmapped text). Items with a non-usable word under
  v2 are removed from every arm.
- Recogniser: Omni CTC 3B v2 (bf16, greedy; sha-checked), CER against the orthography, failed-as-empty.
- Speaker similarity (`spk_sim.py`): reported; validated only for EU (MLS de es fr it), diagnostic for AFR.

## Decision rules (per African language; `score_microtrain.py`, margin δ = 0.02 absolute CER)

- CER NEW − OLD with a 95 % sentence-cluster bootstrap CI (10,000 resamples, seed 20261204, both seeds / voices of a
  sentence kept together): SUPERIOR if upper < 0; NON_INFERIOR if upper < δ; INFERIOR if lower > δ; else
  INCONCLUSIVE.
- Empty / failed and gross (CER ≥ .5) items: NEW may exceed OLD by at most max(1, 5 % of items).
- Duration: median per-item NEW/OLD generated-duration ratio within [0.90, 1.10].
- **PASS** = every one of the nine languages SUPERIOR or NON_INFERIOR, with no empty / gross / duration regression.
  **FAIL** = any language INFERIOR or with an empty / gross / duration regression. Otherwise **INCONCLUSIVE**.
- Secondary (reported, not decisive): EU retention with the same rule; BASE beside both arms.
- Expected improvement where the fix is acoustically real (zu / xh ɓ, ŋɡ, zu ǁ; rw ʃ; ha t͡sʼ): CER NEW − OLD on the
  items whose text contains the changed spelling (direction with CI). ASR CER is orthographic, so this is
  descriptive only. **Phonetic contrast cells: INCONCLUSIVE** for ɓ, ŋɡ, ǁ, rw ʃ, ha t͡sʼ — the capability matrix has
  no calibrated instrument for them (click presence is a development cue, AUC .84 zu / .89 xh, click type .53–.70:
  EXISTS_UNCALIBRATED). Never reported as PASS.
- Power (stated in advance): with 24 sentences × 2 seeds the CI half-width measured on existing evaluations is about
  0.01–0.05 CER (smoke on E/N vs E/A); INCONCLUSIVE is a likely outcome for the noisier languages (rw, yo, sw). An
  INCONCLUSIVE result does not authorise the migration; it calls for a larger held-out set, not a re-reading.

## What a result authorises

PASS → the v2 frontend may be used for the next Mixed23 training (MIGRATION_PLAN.md). FAIL or INCONCLUSIVE → no
switch; the readout names the languages and the next step.

## Placeholder status (2026-12-04)

The five clean-room packs (zu yo ha lg rw) are not yet integrated into `g2p/v2/` in this branch; the harness has been
smoke-tested end to end on the placeholder v2 tables (`manifests/smoke_placeholder_a8f8809`,
`arms_smoke_placeholder`). The real run uses a snapshot containing the packs; the GPU jobs check `arms/PREP_PASS`,
written only by `finalize.sh` on that snapshot.

## Amendment 1 (2026-12-04, before any GPU job): matched-order criterion

Original criterion (Design, "Matched order"): the first-segment replay identical in both arms. **Result on the smoke
arms (placeholder tables): NOT identical** — 19,030 of 19,094 replayed paths have the same count (99.66 %).
Cause (VERIFIED in the trainer, africa-tts b4508ae `training/dataloader/loader.py:397`): batches are length-bucketed
on audio frames + the number of text tokens, so any relabel that changes token counts reorders a few batches; exact
identity is unreachable without changing the trainer config (`num_bucket_batches: 1`), which would make both arms
differ from the parent's recipe. Revised criterion, used by `prep_arms.sh` / `finalize.sh` (`REPLAY_MATCHED`): ≥ 99 %
of replayed paths with the same count and every language's replayed samples within 2 % (relative) of the twin.
Smoke: PASS (largest deviation en −0.8 %, African languages within ±0.6 %). The residual is a documented limitation of
the matched design, symmetric by construction (same rows, weights, seed).

STIT preflight on both smoke arms: WARNING only, identical in both: no speaker field (FLEURS / CV manifests carry
none: speaker separation NOT VERIFIED) and no validation rows for xh / sn (inherited from arm N's balanced
validation file). Accepted for this comparison; recorded.

## Amendment 2 (2026-12-04, before any GPU job): final preflight on the clean-room packs

Snapshot `code-g2p-3cab5b8` (packs integrated) → `manifests/mixed23_data_N_v2_3cab5b8/{OLD,NEW}`, arms in `arms/`,
`arms/PREP_PASS` written by `finalize.sh`. All preflight conditions PASS: twins (469,301 lines), serving parity 1.0 in
all nine languages, UPB v2 unknowns 0, no collisions (195 segments), heldout PASS, eval IPA map 232/232 with 0
mismatches, data_gate / verify / resume parent + pre / E4 PASS on both arms, REPLAY_MATCHED PASS (99.96 % same count),
STIT preflight WARNING only (same two warnings as amendment 1). Excluded from both arms (unique rows): lg 5, rw 1,
sw 2, yo 3. Flags recorded only (no targeted cell): lg_initial_ng_apostrophe 634 rows, zu_unresolved_syllabic_m 201,
yo_duplicate_tone_mark 44, yo_conflicting_tone_marks 12. Agreement with the old labels (measurement): zu .089, lg .441,
yo .468, ha .688, rw .683, xh .692, sn .807, am .962, sw .968. NEW labels use 118 tokenizer rows that the OLD labels never
use (e.g. ɽ ɸ kʷ ɡ͡ba).
