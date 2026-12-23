# Dataset timing contract design (2026-12-23)

Goal: propagate word/phone timings through UPB builders WITHOUT altering
historical datasets, enabling explicit-progress supervision (word level
first) and calibrated measurers. No phone timings are invented from
word spans; derived allocations are tagged as estimates with method.

## Row schema (additive; old readers unaffected)

```json
{
  "audio_id": "<stable id>", "audio": "<path>", "audio_sha256": "...",
  "text": "<raw orthography>", "ipa": "<word-aligned IPA>",
  "language": "pt", "speaker": "...",
  "words": [{"word": "IPA-word", "start": 0.12, "end": 0.44,
             "conf": 0.93}],
  "phone_spans": [{"phone": "a", "start": 0.12, "end": 0.20,
                   "source": "aligner:omni-ctc2",
                   "conf": 0.87}] ,
  "speech_bounds": {"start_s": 0.10, "end_s": 4.31, "method": "stit.speech_bounds/0"},
  "pauses": [{"start": 1.02, "end": 1.31, "source": "bounds+words"}],
  "timing_provenance": {
    "aligner": "omni_align/omni-ctc-v2", "aligner_rev": "...",
    "source_manifest": "train_ipa.jsonl@sha256:...",
    "join": {"audio_id": "...", "text_sha256": "...", "ipa_sha256": "..."},
    "joined_at_rev": "..."
  }
}
```

Rules:
1. `words[]` copied VERBATIM from the source manifest (numbers not
   rounded/recomputed); join key = audio_sha256 (primary) verified by
   text_sha256 + ipa_sha256 equality; any mismatch -> row keeps
   `timing_provenance.join = "mismatch:<field>"` and NO timings copied
   (fail-closed, visible).
2. Collisions (same audio_sha256, different texts) -> ambiguous:
   timings withheld, counted in build report.
3. `phone_spans` only from an actual phone aligner run
   (`source` names it); uniform within-word allocation, if used for
   WEAK supervision, must use `source: "derived:uniform-in-word"` and
   never feed gates. (Owner rule: do not invent phone timings.)
4. Times in seconds (float, audio-clock). Codec-frame conversion is a
   CONSUMER operation with explicit fps (12.5) recorded at use site:
   frame = round(t * 12.5); span [start,end) in frames documented per
   consumer (inclusive/exclusive pinned by tests).
5. Invalid timings (end<=start, outside [0,duration], non-monotonic
   words) -> row flagged `timing_invalid: <reason>`, timings retained
   but excluded from supervision by default; counted in build report.
6. Confidence: aligner-reported when available; else absent (never
   fabricated). Confidence filtering is a training-side choice.
7. Historical datasets immutable: builders read source manifests,
   write NEW pool manifests; provenance records source sha256.

## Deterministic re-join (procedure)

```
for pool_row in pool:
    cand = index_by_audio_sha[pool_row.audio_sha256]   # rows without a sha256 never join
    if none: timing_status = "no_source"
    elif multiple distinct (text,ipa,words): "ambiguous"
    elif sha(text)!=src or sha(ipa)!=src: "mismatch"
    elif source carries no words: "no_timings"          # never a silent empty join
    elif duration map supplied and row absent from it:
        "timing_invalid:duration_unknown"               # check must not be skipped silently
    else: copy words[] verbatim; timing_status="joined" (or timing_invalid:<reason>)
report: counts per status + invalid-timing rows (no silent drops)
```

## Synthetic test harness

`timing_rejoin.py` (same dir): pure join implementation + synthetic
manifests covering joined / no_source / ambiguous / mismatch /
invalid-span / collision cases. Runs on Mac CPU now; on DGX it runs
against real pool manifests (P0 companion measurement: words[]
coverage of current pools — ROADMAP P0-1b).

## Supervision usage tiers (from DATASET_TIMING_AUDIT.md, corrected)

- Word-level fractional progress: usable now (weight by word duration;
  short words carry proportionally larger boundary error — Neon #3).
- Phone-level: only from a real phone aligner with calibration
  (blocked on measurer recovery); uniform allocation = weak aux loss
  at most, tagged derived.
- Pauses/bounds: STIT bounds already in pools; pauses derived as
  bounds-minus-words gaps (labelled derived).

## Harness verification (2026-12-23, filone timing)

The committed harness originally covered 5 statuses. An extended probe
(12 cases) against that implementation found **4 fail-open defects** —
silent wrong output, not expected refusals — plus 7 correct behaviours
and 1 correct join. All defects are fixed in `timing_rejoin.py` and pinned
by `tests/test_timing_rejoin.py` (also in the UPB CI pure list):

| Case | Original behaviour | Verdict |
|---|---|---|
| A identical duplicate sources | joined | correct |
| B duplicates agree on text/ipa, disagree on words[] | joined (first source silently) | **defect -> ambiguous** |
| C matched source, words absent | joined with `words=[]` | **defect -> no_timings** |
| D matched source, `words=[]` | joined with `words=[]` | **defect -> no_timings** |
| E IPA-only mismatch | mismatch | correct |
| F word beyond supplied duration | timing_invalid | correct |
| G duration map given, row absent from it | joined (check silently skipped) | **defect -> timing_invalid:duration_unknown** |
| H overlapping words | timing_invalid | correct |
| I both rows missing audio_sha256 | joined via the None key | **defect -> no_source** |
| J source sha missing only | no_source | correct |
| K NaN word start | timing_invalid | correct |
| L adjacent words (start == previous end) | joined | correct |

So the earlier "11/12" reading does not survive decomposition: the
original 5-case suite was green, but the extended contract surface had
5 wrong behaviours in 4 defect classes, all of the silent-valid-output
kind this contract exists to prevent. No historical dataset is modified:
the re-join is a read-only derivation producing new pool manifests, and
rows that do not join keep their original fields with a visible status.

Independent supervision value (usable regardless of the EOS solution):
word-level progress targets for training (duration-weighted), pause
structure from bounds-minus-words, cross-estimator agreement filtering
(words[] span vs STIT bounds), and word-boundary voice-prompt cuts
(legacy trainer use). Phone-level supervision remains blocked on a
calibrated phone aligner; uniform in-word allocation stays
`derived:uniform-in-word`, weak-loss only, never a gate.
