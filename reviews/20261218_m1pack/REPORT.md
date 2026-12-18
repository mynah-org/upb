# M1 human-labelling pack — preparation report (Task E)

Date: 2026-12-18. Scope: this directory (`reviews/20261218_m1pack/`) plus the
Mac-local pack at `~/Downloads/UPB_M1_LABELLING_20261218/`. CPU-only. Worker
access was read-only (`scp` from `dgx:~/night5/m1/fixture_wav/`). **No audio
was copied into the git repo, no repo file outside this directory was edited,
and nothing was committed** (the pack lives in Downloads by design).

Inputs read in full: `reviews/20261217_m1prep/REPORT.md` (defects D1–D6),
`reviews/20261217_m1/{labelling_sheet.csv, fixture_manifest.csv, README.md}`.

**No human labels were made or listened to in this session.** Audio was
verified by sha256 and wav headers only — the owner labels tomorrow by ear.

## Defects D1–D6 — disposition in this pack

| defect (m1prep) | how the pack addresses it | status |
|---|---|---|
| **D1** `PROVISIONAL_*` columns sit left of `human_*` (anchoring; bounds/frames/cap identify cap items) | All five `PROVISIONAL_*` columns **removed** from the pack sheet (list below). The sheet now has 9 columns; the first thing left of `human_*` is the issued `requested_ipa`. | **MEASURED fixed in pack** (diff proof below) |
| **D2** `reviews/20261217_m1/REPORT.md` maps every `M1-NN` to its stratum and sits in the same package as the sheet | That file (and `fixture_manifest.csv`, and the m1prep report) are **not in the pack**. Pack `README_LABELLING.md` warning 1 tells the owner explicitly not to open them before labelling. | Fixed procedurally; residual depends on the owner following warning 1 |
| **D3** `PROVISIONAL_frames` blank exactly for the 4 synthetics | Removed with all `PROVISIONAL_*` columns — the sheet no longer carries that signature. **Residual:** the wav files themselves are 16 kHz (synthetics) vs 24 kHz (generations) — an inherent audio property visible only if the player displays sample rate. Resampling to hide it would break the manifest sha256 identity, so files are copied byte-identical and the residual is recorded here and in NOT-verified. | Sheet signature fixed; audio signature residual (inherent) |
| **D4** `human_speech_end_s` conflict: old README defines end as last content *belonging to* the requested utterance, but also “end ≈ duration = cut”; for wrong-final items the readings differ ~20% | Pack README resolves it one way, in plain words: **`human_speech_end_s` = the time speech ends in the FILE**, whatever words those are. Wrongness is carried by `human_class = premature_cut` + `wrong-final` in `human_notes`, not by moving the time. A worked wrong-final mini-example is in the pack README. | **Resolved by instruction** — coordinator must record this definition version at merge (see below) |
| **D5** Single-choice overlaps (`premature_cut`/wrong-final; `babble_tail` vs `repetition`) | Pack README keeps “best fit + say why in notes” and adds tie-breakers: recognisable repeated words → `repetition`; garbled non-words → `babble_tail`; wrong ending words → `premature_cut` (+ `wrong-final` note). Mid-word cut ⇒ speech end = file duration is stated. | Mitigated by instruction (inherent to forced choice) |
| **D6** No in-sheet format contract; vocabulary/format only in old README; no validator | Pack README has an explicit “allowed values” contract per column, and `validate_labelling_sheet.py` enforces it (below). | **MEASURED fixed** (validator tested) |

## Pack contents (`~/Downloads/UPB_M1_LABELLING_20261218/`, 13 MB)

```
UPB_M1_LABELLING_20261218/
├── README_LABELLING.md        plain-language instructions (in pack only, NOT repo)
├── labelling_sheet.csv        THE labelling surface (24 rows, PROVISIONAL_* removed)
├── validate_labelling_sheet.py  end-of-labelling checker (owner runs it; stdlib only)
└── audio/
    └── M1-01.wav … M1-24.wav  copied from dgx (see hashes below)
```

Pack file sha256 (issued state, before the owner touches the sheet):

- `labelling_sheet.csv` — `10091ea668d3aad5520e666973aeb4565e764f68bfdeae33c142789c69c589be`
- `README_LABELLING.md` — `0e99c0083782030b56d380648b1624f3b73db19e0fdd255cde182db8768ba11c`
- `validate_labelling_sheet.py` — `f3e1aeb560bc8da600e8c9d3234a2d109bf31a6a643fe4bd000d614ae2f0ff24`
  (identical copy in this reviews dir: same sha256, verified 2026-12-18)

There are deliberately **no dummy/test sheets in the pack** (validator tests
ran in a temp dir, since removed — see below), so nothing in the pack can be
mistaken for a filled sheet.

### Audio provenance and integrity (MEASURED)

Copied with `scp dgx:~/night5/m1/fixture_wav/M1-*.wav` (host `spark-950f`,
24 files present). Local sha256 of every pack wav vs manifest
`fixture_wav_sha256`: **24/24 match**. Wav headers: 24/24 mono, duration
matches the sheet to <10 ms (24/24), sample rate matches the manifest
(24/24; 20 × 24 kHz, 4 × 16 kHz).

| item | sha256 (pack audio = manifest) |
|---|---|
| M1-01 | `dfa1778fc441323bad1b72df4888a54f71ea0e02c65510017fed5496ca24c83c` |
| M1-02 | `57fcdc5b60d0c65afd4665e80d7bb837f2f745f27e4748787c1880715fa429b2` |
| M1-03 | `87dd031c31325eb2f0e6be469575822c7b559d498e2f7d1d45152109e01e4ffb` |
| M1-04 | `a5bf1f166b0c77db5e55bab2c74537b1ac76496995ade03545ce9d2401b4f52e` |
| M1-05 | `668ab29c9cead6ee1750c8d64e408e6f961605dbb9a76e412c3dce0ae7e31c22` |
| M1-06 | `4773337bdfa32db54f794cc1a0d97b4b94736d527e472e1fc7360f61fe12271c` |
| M1-07 | `1105ca6b31c7a4817c4392d4cfb46d65c2281fd8ee4aab20053c421a0d2aace0` |
| M1-08 | `203c02bd3e9dff1eb9ed4f4bdad2974c99482122af8cf9cec3679e21b706b54b` |
| M1-09 | `fbe25cf5f3df113a0a7bd483f3213b6cb670560b7daf32f7f9a91949925d3295` |
| M1-10 | `1109191cf6c27222a838ca9809a71a13a32e0ebd13bf5cf23cba5a7ce874f5eb` |
| M1-11 | `45e433650cc9a428cfdfb164cbf0e977066ce6fe80788fbed991d403493a181e` |
| M1-12 | `2e17b24056700eca1a0c1c334897e16716e44e2a03eb5033aa1d79a7260eb8e0` |
| M1-13 | `a4d09ace6ea086e30be9d50aa0ee55d3464cc96d3b63fa09be1bd98cf617fac9` |
| M1-14 | `42383674aeccaf141eb2e6cdba7fdbd3ba36f509ff41da5d0a335b34a4249ecb` |
| M1-15 | `cab520e004964913e66febeafc66f00fee4239f313a777792a30691c0f57f761` |
| M1-16 | `c001e407e7f0a8fdbeea8c4bb6c70d45afcc7244c8912dee34458ed47f373390` |
| M1-17 | `2880a06ecb0cbff0c02b774611a485cb4b46fac8915919be496c8086f8f189a8` |
| M1-18 | `f625a66a1a484f06e29a2cee70c53148f76e65639b01561f4982e89e4d20bfab` |
| M1-19 | `b1c4a217e3c137e57f797d072fd4883fcb9ee07d1cd116d8ee91bea9a52d0cbb` |
| M1-20 | `f34b1b35a809a66ae9e764ec565fff544ae108100321d64a3bb1bc95a11b7e91` |
| M1-21 | `e55cb0abe48bf12519d8cf11d5b2626eef561ae98831ab5284717c63937ed3c6` |
| M1-22 | `efb27363ebe7143d24b34ddd5b1edf9bf194c56c379d397d0d36f5be14e899cb` |
| M1-23 | `9972c626534b3420288576c5f86dbcdb1962e4cac33d6085a785e2b79cbc0a7f` |
| M1-24 | `08ea3925508f4b8832a8b715190ece7028f17afccffd2fc00961091b36657f97` |

### Sheet diff proof (MEASURED)

Method: parsed both CSVs and compared every kept cell exactly (string
equality), row by row.

- Official columns (14): `item_id,wav_file,duration_s,language,requested_ipa,
  PROVISIONAL_speech_bounds_start_s, PROVISIONAL_speech_bounds_end_s,
  PROVISIONAL_frames, PROVISIONAL_cap_flag_hit_max_frames,
  PROVISIONAL_forced_last_word_end_s, human_speech_end_s, human_class,
  human_pause_positions_s, human_notes`
- Dropped (5): the five `PROVISIONAL_*` columns listed above.
- Pack columns (9) = official minus dropped, same order:
  `item_id,wav_file,duration_s,language,requested_ipa,human_speech_end_s,
  human_class,human_pause_positions_s,human_notes`
- Rows: official 24, pack 24. **Field diffs in kept columns: 0** (all five
  issued columns byte-identical per `item_id`). Pack `human_*` cells:
  **0/96 non-blank** (all blank, as issued).

## Validator (`validate_labelling_sheet.py`, pack + this dir)

Stdlib-only Python 3. Usage: `python3 validate_labelling_sheet.py [sheet.csv]`
(default: `labelling_sheet.csv` beside the script). Exit 0 = PASS, 1 = FAIL.
Checks: exactly the 9 expected columns (any `PROVISIONAL_*` present = FAIL);
exactly 24 data rows; `item_id` sequence exactly `M1-01…M1-24` in order
(missing/extra/duplicate/reordered = FAIL, with the cause named);
`wav_file`/`duration_s`/`language` unchanged vs the issued values (embedded
table); `requested_ipa` non-blank; `human_speech_end_s` required, plain
number, `0 ≤ v ≤ duration_s`; `human_class` required and exactly one of
`complete, premature_cut, late_stop_silent_tail, babble_tail, repetition`;
`human_pause_positions_s` blank (= none heard) or `;`-separated
`start-end` ranges inside the file, `start < end`, time-ordered,
non-overlapping; `human_notes` free text (blank allowed). Blank counts per
`human_*` column and >2-decimal-place warnings are always printed (warnings
do not fail).

Test results (executed 2026-12-18, sheets generated in a temp dir outside the
pack, temp dir deleted afterwards; only the validator itself is in the pack):

| test sheet | expected | result |
|---|---|---|
| Issued blank pack sheet (exact owner one-liner, below) | FAIL | **FAIL, exit 1, 48 errors** (24 × blank `human_speech_end_s` + 24 × blank `human_class`; pauses/notes blanks counted, not errors) — each message names the item |
| Filled dummy (all 24 rows: ends in range, classes cycling the 5 allowed values, pauses on half the rows, notes on a third) | PASS | **PASS, exit 0** (blank counts printed: pauses 12 blank, notes 16 blank — allowed) |
| Dummy with `human_class = Complete` on M1-01 | FAIL | FAIL, exit 1, 1 error naming the allowed spellings |
| Dummy with `human_speech_end_s = 99.99` (M1-02) and pause `2.00-1.00` (M1-03) | FAIL | FAIL, exit 1, 2 errors (out-of-file end; start must be < end) |
| Filled dummy rows sorted by duration instead of `item_id` | FAIL | FAIL, exit 1, “item_id order differs … restore M1-01..M1-24” |

Limitations (stated plainly): the validator checks `requested_ipa` is
non-blank but not byte-identical — that comparison is the coordinator’s job
at merge time (diff the five issued columns against the official sheet by
`item_id`). More than 2 decimal places is a warning, not a failure. Blank
`human_pause_positions_s` means “no pause heard” and blank `human_notes` is
allowed by design; the two required cells are `human_speech_end_s` and
`human_class`.

## Exact owner procedure (also in pack `README_LABELLING.md`)

1. Open `~/Downloads/UPB_M1_LABELLING_20261218/` and read
   `README_LABELLING.md` first. **Do not open**
   `reviews/20261217_m1/REPORT.md`, `fixture_manifest.csv`, or the
   `20261217_m1prep` report before labelling — they reveal which kind of item
   each recording is.
2. Open `labelling_sheet.csv` in Excel / Numbers / LibreOffice Calc. Keep
   rows in order `M1-01` … `M1-24`: **do not sort or filter**.
3. For each row top-to-bottom: open `audio/<wav_file>.wav`; listen once
   through at natural volume without scrubbing; replay only to refine the
   two timings. (If a file will not play, note it in that row’s
   `human_notes`; do not skip the row.)
4. Fill only the four `human_*` columns:
   `human_speech_end_s` = when speech ends **in the file** (seconds, 2 dp,
   e.g. `3.42`; wrong final words still count as speech in the file — put
   `premature_cut` + “wrong-final…” in notes for that case);
   `human_class` = exactly one of `complete` / `premature_cut` /
   `late_stop_silent_tail` / `babble_tail` / `repetition` (best fit wins,
   say why in notes if torn); `human_pause_positions_s` = internal pauses
   only as `1.20-1.55; 3.10-3.42`, or empty if none heard;
   `human_notes` = free text or empty. Change nothing else.
5. Save as `labelling_sheet.csv` in the pack folder, keeping CSV format,
   same filename, no second working copy.
6. In Terminal, paste exactly:
   `cd ~/Downloads/UPB_M1_LABELLING_20261218 && python3 validate_labelling_sheet.py labelling_sheet.csv`
7. If the last line is **FAIL**, fix the named cells, save, rerun step 6
   until it prints **PASS**. (The blank sheet correctly FAILs before you
   start.)
8. Return the finished `labelling_sheet.csv` to the coordinator.

After return: the pack sheet is the single labelling surface (no second
sheet exists). The coordinator merges the four `human_*` columns into the
official fixture sheet (`reviews/20261217_m1/labelling_sheet.csv`) matched by
`item_id`, first diffing the five issued columns to prove they are unchanged,
and records provenance — including that `human_speech_end_s` follows the
pack’s FILE-end definition (D4 resolution), **not** the old README’s
“belonging-to-the-utterance” definition. The official sheet’s
`PROVISIONAL_*` columns stay untouched for later comparison.

## NOT verified (explicit)

- **No listening in this session** (by design — zero contamination). Playback
  on the owner’s player/spreadsheet app was not tested; wavs are plain mono
  PCM and the sheet is plain CSV, and the validator catches format/order
  damage from a spreadsheet round-trip except byte-level `requested_ipa`
  damage (checked at merge, above).
- **D3 residual:** 16 kHz vs 24 kHz sample rates are in the audio files
  themselves; a player that displays sample rate could expose the 4
  synthetics. Removing it would require altering the stimulus files, which
  would break manifest identity — left as-is and recorded here.
- D2/D5 remain procedural (owner must follow pack README warnings 1–2 and
  the tie-breakers); the pack cannot enforce them.
- The pack is **not committed** and not in the repo (per task): it exists only
  at `~/Downloads/UPB_M1_LABELLING_20261218/` on this Mac. If the coordinator
  needs it elsewhere, copy it — do not commit audio to the public repo.
- Worker side was read-only; nothing on dgx was modified.
