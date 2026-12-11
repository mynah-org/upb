# STIT: EOS calibration, coverage loss, twin confusion, recipes + private playbooks (Mac, 2026-12-04 morning)

Agent session on the Mac only (no remote hosts, no GPU, no data). STIT worktree
`~/source/personal/mynah-stit-wt-integration`, branch `integration/2026-12`. Local commits only: **NOT pushed, no tag,
no release.**

## Commits (integration/2026-12, on top of 6c2f42a)

- `19a0c03` Add EOS calibration, twin confusion and low-power reporting to the adaptation gate, and a coverage-loss audit
- `06ba2d8` Document acquisition recipes and mark the replay root cause as supported

Tests: `.venv/bin/python -m pytest -q` → **477 passed, 4 skipped** (was 466 + 4; +11: 7 in `tests/test_adaptation_gate.py`,
4 in `tests/test_coverage_loss.py`; `tests/test_training_contract.py` fixture extended). `ruff check .` clean.
Privacy grep on the diff (hosts, home paths, model / dataset / person names, assistant references): clean.

## Part A — what was built

### A1. `eos_calibration`: sixth required dimension of `stit regress --adaptation backbone`
- Default gates `regress.eos_gates(N)` (fixture `cases/adaptation/eos_calibration.suite.json`), section `eos`, added
  automatically in backbone mode when the spec has no gate of this dimension: `eos.empty`, `eos.last_phone_missing`,
  `eos.cap_hit`, `eos.long_trail`, grouped `by: "length"` (`short` = ≤ N requested phones, `long` = more; N =
  `--eos-short-phones`, default 16, or spec `short_phones`), PAIRED only vs the baseline (margins .02 / .02 / .02 / .05).
- Dimension measured only with a baseline, a non-empty short stratum and a paired short row of EVERY measure; otherwise
  INCONCLUSIVE (NOT MEASURED) with the reason ("no short-utterance stratum", or the list of missing measures).
- `genaudio`: `frames` ≤ 2 (`CFG.empty_max_frames`) in a generation row marks the output `empty` (as well as near-zero
  active speech, energy estimate); `attempted()` records `n_phones` (from `ipa`).
- `recognition`: new measure `last_phone_missing` (truncation reading: some optimal alignment deletes the last requested
  phone, i.e. dropping it lowers the edit distance by exactly 1; a substitution counts as reached); added to
  `calibrate-recognition` cells (clean_fp). `--eos-content-langs` restricts that gate to calibrated languages (a pooled
  row needs a cell for every language in it).
- Case `case:post-adaptation-eos-short-utterances`: 8 of 160 short items per language stop at once → `eos.empty[short]`
  FAIL (+.05 [.026, .074]) while per-language `gen.empty` stays non-FAIL (paired PASS, absolute WARN) — the dilution
  seen on the real data.

### A2. `stit coverage-loss BEFORE.jsonl AFTER.jsonl` (new module `stit.coverage_loss`)
- Capability discovery first (`stit capabilities --search coverage|atlas|inventory`): reuses `stit.atlas.build` (phone
  counts per language under the segmentation contract) and `atlas.stream` (extended: speaker, start, has_duration).
- Per language: rows, distinct rows, UNIQUE hours (distinct (path, start), never weighted; prompts not counted),
  speakers, phone inventory, tokens per phone, contrast pairs (default: phones with marks whose plain base is in the
  language's inventory, e.g. tˤ|t, kʰ|k, aː|a; plus `--pair 'ħ|h'`), segments leaving the whole vocabulary.
- Defaults (`CFG`, `--config`): FAIL > 50 % unique hours or speakers lost; FAIL when a language / phone (≥ 1 token) /
  contrast member / vocabulary segment disappears; WARNING > 20 % hours or speakers, a contrast member < 20 tokens, a
  phone losing > 50 % of ≥ 20 tokens. Manifest-only mode (`--manifest-only`): rows without `duration` → that language's
  hours NOT MEASURED (blocks). With audio access, missing durations are read from file headers. JSON + text table.
- Case `case:cleaning-coverage-loss`, fixture `cases/coverage_loss/{before,after}_clean_split.jsonl` (synthetic: aa
  loses 25 % → WARNING; bb loses 76 %, 3 phones incl. the only pʼ / d͡ʒʲ rows → FAIL, contrast pʼ|p lost).

### A3. Twin confusion + low power
- `--acquired LANG:MARKED|UNMARKED,...` (or spec `"acquired"`): contrast preservation then also requires, per contrast,
  a paired gate with `"twin": {"marked", "unmarked"}` (measure true = unmarked twin judged marked;
  fixture `cases/adaptation/twin_confusion.suite.json`); missing → NOT MEASURED naming "aa: h judged ħ".
- Every INCONCLUSIVE gate row gets `power`: `low_power` (estimate inside the pass region; `units_needed` approximate:
  half-width scaled as 1/√n; rule of three 3/margin at zero change) or `possible_effect` (estimate at / beyond the
  margin). A measured dimension's row now carries the WORST outcome of its confirmatory gates (behaviour change: before,
  PASS meant only "measured"), with `reason_code` low_power (+ `units_needed`) / possible_effect / effect /
  inconclusive; `report.adaptation.low_power` lists them.
- Case `case:twin-confusion-after-acquisition`: .41 → .64 on 44 items → FAIL; balanced (one fewer) → PASS; 5 up / 6
  down → INCONCLUSIVE low_power, units_needed > 44; 8 up / 4 down → possible_effect.

### A4. Docs
- New `docs/recipes-acquisition.md`: corrected replay (SUPPORTED), balanced twin exposure (PARTIAL), contrastive twin
  margin (EXPERIMENTAL, result PENDING), post-adaptation EOS check + head refit (check: PROCEDURE; cause split
  INCONCLUSIVE; refit PENDING), coverage-loss audit (PROCEDURE), frozen pre-registered gates with PASS limitation flags
  (PROCEDURE), low power → more independent items (PROCEDURE). Generic wording, no model / host / dataset names.
- `docs/case-study-replay-prompt-contract.md`: root cause SUPPORTED by the matched correction (−.021 [−.037, −.006] /
  +.007 [−.009, +.024] vs +.068 / +.225), with the non-matched aspects stated (evaluation prompts also rebuilt; 1500 vs
  4000 steps; one seed; recogniser / probe evidence, no listening); dimension table now six rows.
- `docs/cases.md` (3 rows + 3 sections; replay case → SUPPORTED), `docs/regression.md` §12 additions + new §14,
  `docs/capabilities.md` matrix rows, README command table + docs index, CHANGELOG [Unreleased]; capability entries
  `coverage-loss`, `stit.coverage_loss`, the three `case:` entries; `regress` entry extended.

## Part B — private files edited (append / insert only; nothing deleted; diff vs backup: 0 removed lines)

- `research/upb/ACQUISITION_PLAYBOOK.md`: new §6 "Update 2026-12-04 morning" — 6.1 corrected replay / SUPPORTED;
  6.2 full gate (five dimensions, frozen rule sha dd3d752c, flags on every PASS, content-only gate ≠ validation);
  6.3 Kabyle (acquisition numbers, h → ħ diagnosis, K2 balanced result, KC PENDING, encoder untrained columns, ç
  defect, realignment PRESERVED, access PENDING); 6.4 Tamil empties + EOS-check rule; 6.5 cost table (GPU seconds;
  K2 / KC actual seconds PENDING); 6.6 coverage-loss lesson (UPB-23 not replaced); 6.7 low power rule; 6.8 mistakes.
- `research/upb/EOS_PLAYBOOK.md`: §7 "After every backbone adaptation" (frozen head, spike at frames 1–2, two causes,
  short-stratum check, refit candidate PENDING); §8 A8 / A9 guidance pointers (A9 table summarised; **A8 confirmation
  tables not read → PENDING in the notes**).
- `research/upb/PLAN.md`: dated block "State at 2026-12-04 morning" above "Canonical direction" (validated / blocked /
  pending / next gates + evaluator limits).
- `research/upb/STATE.md`: dated block above the 2026-12-03 snapshot.

## NOT VERIFIED

- Nothing ran on real data (no data on the Mac). The worker generation manifests may not carry `frames`, `hit_cap` or
  `ipa` per row: without `ipa` an item has no length stratum (→ eos_calibration NOT MEASURED); without `frames` only the
  energy-based empty is used.
- `last_phone_missing` has no calibration cell anywhere yet: rerun `calibrate-recognition` on real speech to get cells,
  otherwise `eos.last_phone_missing` is UNSUPPORTED and the dimension stays NOT MEASURED.
- `units_needed` is an approximation (same estimate and spread), not validated against real re-reads.
- EOS margins (.02 …) and N = 16 are engineering defaults; at .02 a zero-change pass needs 150 independent short items.
  The private frozen gate (empty limit .01) is a different rule and was not changed.
- coverage-loss thresholds uncalibrated; default pairs include length pairs (aː|a) and a single-token phone loss FAILs
  (strict by design, configurable). Not run on the real `mls23` → `mls23clean` manifests (worker A); suggested:
  `stit coverage-loss data/mls23/train.jsonl data/mls23clean/train.jsonl --field-map path=...,transcript=ipa`
  (field names to check), expected FAIL on rw and the six vocabulary segments.
- Lab copy of STIT on worker B (`~/stit-integration`) not updated (no remote access in this session).
- KC, TAE, KR4r, A8 confirmation, power_and_reconnect, eval_recovery2: results PENDING / not read here.

## Decisions for the owner

1. Review and GO for pushing the four integration commits (698b741, 6c2f42a, 19a0c03, 06ba2d8) to `main`.
2. EOS defaults: N = 16 and margin .02 (vs .01 in the private frozen gate, which needs ~300 zero-change items).
3. Twin confusion is required only when `--acquired` is declared; make it mandatory for any acquisition readout?
4. Behaviour change: `adaptation.<dimension>` rows now carry the dimension's worst gate outcome instead of "measured =
   PASS". Accept, or keep a separate `requirement` row?
5. coverage-loss strictness: FAIL on the loss of a single-token phone (`min_tokens_before` 1) and on length-mark pairs.
