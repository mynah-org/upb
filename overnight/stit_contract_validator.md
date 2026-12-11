# STIT: Training Contract Validator + backbone-adaptation readout gate (overnight 2026-12-03)

Worktree: ~/source/personal/mynah-stit-wt-integration (branch integration/2026-12). Local commits only; NOT pushed.

## Commits
- 698b741 Add the prompt-target training contract and backbone-adaptation readout gates
- 6c2f42a Document the replay prompt-contract case study and its gates

Tests: `.venv/bin/python -m pytest -q` -> 466 passed, 4 skipped (was 457; +9 in tests/test_training_contract.py). `ruff check .` clean.

## 1. `stit training-contract` (new module src/stit/training_contract.py)
Usage:
    stit training-contract MANIFEST [--policy backbone|evaluation] [--allow CLASS] \
        [--fields target=NAME,prompt=NAME,speaker=..,prompt_speaker=..,language=..,transcript=..,prompt_transcript=..,
                  prompt_start=..,prompt_end=..,prompt_duration=..,target_start=..,target_end=..,duration=..,
                  self_prompt=..,role=..,id=..]   (NAME may be a|b alternatives)
        [--manifest-only] [--rows-out ROWS.jsonl [--force]] [--config CFG.json] [--out REPORT.json] [--format text|json|md]
Defaults: target filename|audio|audio_path|path; prompt prompt_audio|prompt_path|prompt; language|lang; ipa|text|transcript;
target_start|start; duration|target_duration; role (fallback "all").
- Classes: overlapping / continuation / independent_same_speaker / different_speaker / reversed_segments / no_prompt / unknown.
  Same recording = same resolved path, samefile, or (audio mode) same sha256. No intervals + same recording -> overlapping.
  Missing prompt or target interval otherwise -> unknown. Different recording: speaker from prompt_speaker or from the row
  whose target is the prompt file; missing -> unknown.
- Policy backbone: overlapping FAIL, different_speaker FAIL, reversed WARNING, no_prompt INFO, unknown NOT_MEASURED (exit 1).
  Policy evaluation: different_speaker INFO. `--allow CLASS` downgrades to INFO (recorded); `--allow unknown` refused.
- Boundaries (continuation rows): gap > 1.0 s, prompt outside 2-10 s, target < 0.5 s -> WARNING; audio mode: cut inside
  speech (frames within +-40 ms of target start all above the energy floor) -> WARNING, labelled estimate.
- Transcript (all WARNING, messages start with "HEURISTIC"): identical to the prompt row's / prompt_ipa; starts with the
  prompt transcript; segment rate >1.6x or <1/1.6x the language median (>=8 rows); target end past the recording (audio).
- Speaker: label conflict on a same recording -> FAIL; rows without both ids -> speaker check INCONCLUSIVE.
- Composition: per role x language counts + overlapping share; `composition.mixed_relation_in_role` when languages of a
  role have different dominant classes or only some have overlapping rows (FAIL if a class fails under the policy, else WARNING).
- Output: text tables (role x lang x class; checks with PASS/WARN/FAIL/INCONCLUSIVE/UNSUPPORTED) + findings, JSON report,
  per-row JSONL (--rows-out, never overwrites without --force). Manifest-only: lists the unmeasured checks as one WARNING
  and marks audio checks UNSUPPORTED (never a silent PASS).

## 2. `stit regress --adaptation backbone|table|none`
- Also auto-read from candidate rows `settings.adaptation`; a declared "backbone" cannot be overridden (exit 3).
- Required dimensions: content_preservation (per-lang gate with a computed paired interval vs baseline; default gates
  preservation.existing_languages / preservation.sentences; no baseline -> NOT MEASURED), contrast_preservation (any gate
  with "dimension": "contrast_preservation"; none in the default spec), completeness (content.missing, asr.missing_tail),
  prompt_leakage (content.prompt_leak, asr.prompt_leak), speaker_similarity (speaker.preservation).
- Each -> row adaptation.<dim> in new section "adaptation": PASS = requirement met (a confirmatory row with attempted items,
  usable calibration and measurement contract ok; the gate's own outcome decides in its section), else INCONCLUSIVE
  "NOT MEASURED" -> verdict NOT_MEASURED, exit 1.
- In backbone mode, per-language rows of gates with `needs` that are UNSUPPORTED become role "exploratory" (reported, never
  deciding, never count toward a dimension). Behaviour without --adaptation is unchanged (all 457 old tests pass).

## 3. Cases (src/stit/capabilities.py, docs/cases.md, tests/test_training_contract.py)
- case:replay-self-prompt  -> cases/training_contract/replay_mixed_self_prompt.jsonl (+ replay_rebuilt_continuation.jsonl)
- case:mixed-relation-in-role -> same fixture; message "3 of 5 languages mostly overlapping: aa, bb, cc; 2 of 5 ... continuation"
- case:adapter-readout-without-preservation -> cases/adaptation/voice_only_readout.suite.json (speaker + cap gates only)
Fixtures are synthetic, placeholder paths, no audio; audio tests generate sine tones in tmp.

## 4. Docs
docs/case-study-replay-prompt-contract.md (case study 3; root cause PROBABLE; recovery procedure), docs/regression.md §12-13,
docs/cases.md, docs/capabilities.md rows, README command table + docs index, CHANGELOG [Unreleased].
The case study cites the numbers from the brief (+.068 [.048,.087], replay-only +.225, table-only -.017, 16 of 23 languages)
with no model / host / dataset names.

## NOT VERIFIED
- Never run on the real adaptation manifest or a real readout (no data on the Mac). Field defaults are guesses at the real
  schema; the real manifest may need `--fields`. Whether the real self_prompt rows have intervals (and thus classify as
  overlapping vs unknown) is not checked.
- Cut-in-speech threshold (+-40 ms, 35 dB floor) and all CFG thresholds are engineering defaults, uncalibrated.
- Rate-outlier heuristic only tested on synthetic IPA.
- Root cause still PROBABLE until the corrected-replay run confirms it; the doc says so and asks for the outcome to be recorded.
- Content-hash check reads whole files (sha256) only when paths differ; cost on a large manifest not measured.

## Owner decisions
1. no_prompt is INFO under the backbone policy (assumes the trainer slices the prompt itself). Make it WARNING/FAIL if
   your trainer requires explicit prompts.
2. Same-recording rows with a prompt interval but no target interval are `unknown` (blocking), not assumed "rest".
3. contrast_preservation has no default gate: every backbone readout will be INCONCLUSIVE until a calibrated contrast gate
   (e.g. the retroflex probe cells) is added to the spec with "dimension": "contrast_preservation". Intended, but confirm.
4. Paired PASS still needs `compare.calibrated_by` (existing rule) -> backbone readouts usually end INCONCLUSIVE on the
   paired parts even when all dimensions are measured.
5. Push / merge to main: not done; needs GO.

Suggested real-data run (data host): `stit training-contract $DATA/adapt_train.jsonl --manifest-only --rows-out $OUT/rows.jsonl`
then with audio; expect composition.mixed_relation_in_role on role replay naming the 16 languages.
