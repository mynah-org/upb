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
    cand = index_by_audio_sha[pool_row.audio_sha256]
    if none: timing_status = "no_source"
    elif multiple distinct (text,ipa): "ambiguous"
    elif sha(text)!=src or sha(ipa)!=src: "mismatch"
    else: copy words[] verbatim; timing_status="joined"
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
