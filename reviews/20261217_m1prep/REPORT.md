# M1 fixture verification, word-timing/punctuation audit, minimal boundary design — prep report

Date: 2026-12-17. Scope: this directory only (`reviews/20261217_m1prep/`). No GPU, no
queue entry, no worker writes (read-only ssh `ls`/`sha256sum` + `cpu.sh -` stdin scans on
dgx), no edits outside this directory, no commit. CPU-only, pure-Python where possible.

**No human labels were collected or invented in this session.** Every `human_*` claim below
is about their *absence/format*, verified mechanically.

Evidence classes used throughout (UPB rule 1): **MEASURED** = executed in this session on
real code/files/audio headers; **DOCUMENTED** = read in a cited repo record (not re-executed);
**INCONCLUSIVE/HYPOTHESIS** where the evidence cannot decide. `file:line` cites are to the
current checkout unless marked worker-measured.

Inputs read in full: `reviews/20261217_m1/{REPORT,README}.md`, `labelling_sheet.csv`,
`fixture_manifest.csv`, `build_fixture.py`, `merge_fixture_labels.py`,
`experiments/prosody/boundary_gaps.py`, `build_g1_sidecar.py`, `build_manifest.py`,
`compare_g1_ipa_frontends.py` (frontend sections), `experiments/r9/v2/build_pool.py`,
`experiments/s1/build_dose.py`, the evidence-copy `build_clean_mls23.py`
(`reviews/20261204_independent/evidence/workerA/regression/enc_cond/`), `upbn/{train,acquire3,encoder,schema_v3,phonetics_v2}.py`
(relevant sections), and `reviews/20261216_prosody_audit/REPORT.md`.

## Headline verdicts

1. **Task 1 (fixture): MEASURED complete and self-consistent for owner labelling.**
   24/24 rows, ids/wavs/durations/IPA agree sheet↔manifest with 0 field diffs, all 24
   worker wavs present with sha256 matching the manifest (24/24) and durations matching
   the sheet (24/24, mono, readable). `human_*` cells are 96/96 blank. **Defects are
   anchoring/blinding defects, not completeness defects** (D1–D3 below) plus two minor
   instruction ambiguities (D4–D5). Labelling tomorrow is safe *procedurally* if the owner
   does not read `REPORT.md`'s per-id table or `fixture_manifest.csv` first (D2).
2. **Task 2 (word timings): CONFIRMED dropped, at two exact stages.** Source `data_N` rows
   carry `words[{word,start,end}]` (MEASURED on worker). Timings are used to *cut* audio in
   the pool builders, then dropped from pool rows (`build_clean_mls23.py:68-72`,
   `build_pool.py:110-115` — only split aggregates survive), and validated-then-dropped
   again by the G1 sidecar (`build_g1_sidecar.py:211-217,354-376`). MEASURED today:
   0/11,412 G1 pool rows carry `words[]`. A minimal preservation patch is a sidecar-v2
   export (design in §2.3) — **not implemented here**.
3. **Task 3 (punctuation → none-mode): CONFIRMED, with one precision.** Punctuation *type*
   never reaches a none-mode model: frontends strip it before IPA (MEASURED today:
   0/11,412 G1 pool `ipa` rows contain punctuation) and, even if supplied, v2 and
   v3-`none` featurisation map `,` `.` `?` `;` `!` to bit-identical streams (MEASURED by
   execution in this session). Precision: punctuation *presence* would change the stream
   (extra segment) — the segmenter keeps punctuation when present (`keep_punctuation=True`
   is the deployed default); the erasure happens upstream in the frontend/pool, and the
   type-erasure happens in the schema. Both halves of the earlier finding stand.
4. **Task 4 (design):** cheapest none-mode-learnable boundary signal is a **binary
   acoustically-derived pause token** (reference gap ≥ 0.30 s, the only threshold class
   calibrated as usable in `reviews/20261217_m1/REPORT.md`), encoded as an attached
   punctuation segment in the IPA stream — no architecture change, no orthography, no
   per-language table. Full design + discriminating experiment in §4. Threshold must be
   re-set from the owner's M1 labels before any training use (B0/B1 edge is provisional).

---

## 1. Task 1 — M1 fixture verification for owner labelling

### 1.1 MEASURED consistency (this session)

| check | method | result |
|---|---|---|
| Row count / ids | `csv` parse of both CSVs | 24 rows each; ids `M1-01…M1-24` identical set and order in sheet and manifest |
| Sheet↔manifest fields | per-id compare of duration, language, requested IPA, bounds start/end, frames, cap flag, forced last-word end | **0 diffs** (float-tolerant) |
| Human blanks | non-blank count per `human_*` column | `human_speech_end_s`, `human_class`, `human_pause_positions_s`, `human_notes`: **0/24 non-blank each (96/96 blank)** |
| Sheet columns | header parse | `item_id,wav_file,duration_s,language,requested_ipa, PROVISIONAL_speech_bounds_start_s, PROVISIONAL_speech_bounds_end_s, PROVISIONAL_frames, PROVISIONAL_cap_flag_hit_max_frames, PROVISIONAL_forced_last_word_end_s, human_speech_end_s, human_class, human_pause_positions_s, human_notes` — no stratum/synthetic/speaker column in the owner sheet |
| Strata counts (manifest) | `Counter` | b3_cap 6, b3_normal 6, b3_late_stop 4, fr_cap 2, fr_late_stop 1, fr_normal 1, synthetic_truncated 2, synthetic_wrong_final 2 — matches `reviews/20261217_m1/REPORT.md:21-30` |
| Languages | `Counter` | fr 8, it 4, sw 3, cs 2, en 2, xh 2, yo 2, rw 1 — matches REPORT:39 |
| Worker audio presence | read-only `ssh dgx ls` + `sha256sum` | `~/night5/m1/fixture_wav/M1-01.wav…M1-24.wav`: **24/24 present** |
| sha256 integrity | worker hashes vs manifest `fixture_wav_sha256` | **24/24 match** |
| Durations / readability | worker `wave` module (PCM headers), via `cpu.sh -` | 24/24 durations equal sheet values (2.56–19.20 s; M1-07 = 12.578 s), all mono; 20 gens @24 kHz, 4 synthetics @16 kHz |
| Sheet IPA punctuation | char scan | 0/24 `requested_ipa` rows contain punctuation (consistent with pool frontends, §3) |

The shuffle protocol is as documented: ids assigned after `random.Random(20261217).shuffle`
(`build_fixture.py:300-308`), so sheet order carries no stratum information *by position*.
Selection strata were fixed in code before any listening (`build_fixture.py:11-27,162-206`).

### 1.2 Defects (precise; none invented, none fixed here — fixing the sheet is a coordinator/owner call)

- **D1 — Anchoring by design (moderate).** The `PROVISIONAL_` machine columns are physically
  present in the owner sheet, in columns immediately left of the `human_*` columns
  (`merge_fixture_labels.py:93-108` writes bounds/frames/cap/forced-end into the sheet).
  `duration_s − PROVISIONAL_speech_bounds_end_s` alone identifies the 8 cap items
  (trailing > 9 s for exactly the 8 `cap=True` rows, MEASURED from the manifest), and
  `PROVISIONAL_speech_bounds_end_s` / forced last-word end are near-answers to
  `human_speech_end_s` (DOCUMENTED: forced ends sit within ~0.1–0.6 s of proxy ends,
  `reviews/20261217_m1/REPORT.md:71-72`). The only mitigation is procedural:
  `README.md:28-29` ("Ignore the `PROVISIONAL_` columns until your `human_*` columns are
  filled"). A sheet variant with provisional columns moved to a separate post-labelling
  file would remove the anchor; that change was **not** made here.
- **D2 — Per-id key in the same package (moderate).** `reviews/20261217_m1/REPORT.md:41-66`
  is a table mapping every `M1-NN` to its stratum (including synthetic kind). `README.md`
  warns against consulting `fixture_manifest.csv` before labelling (`README.md:6-7`) and
  lists `REPORT.md` as a package file (`README.md:16`) **without** warning that its table
  is the same key. An owner who opens the package in file order meets the key before the
  protocol says not to. No stratum leaks through the CSV itself (MEASURED above).
- **D3 — Synthetic signature in the sheet (minor–moderate).** `PROVISIONAL_frames` is blank
  for exactly the 4 synthetics (M1-01, M1-03, M1-07, M1-18; MEASURED) because synthetics
  have no generation frames (`build_fixture.py:384-387` sets `frames=None`;
  `merge_fixture_labels.py:101` writes empty). All 20 generations have frames. An attentive
  labeller can therefore identify the synthetic *set* (not the truncated vs wrong-final
  subtype, 2/2). The 16 kHz vs 24 kHz sample-rate difference in the wav files is an
  inherent audio property (MEASURED), visible only if the player displays it.
- **D4 — `human_speech_end_s` definition conflict for wrong-final items (minor).**
  `README.md:31-35` defines the end as the last content *belonging to the requested
  utterance* (wrong-final words do not belong ⇒ end ≈ splice point), while
  `README.md:54-56` offers the heuristic "end ≈ duration means speech runs to the file end
  (cut)". For wrong-final synthetics both readings are defensible and they differ by ~20%
  of the file. Estimand 5 in `reviews/20261217_m1/REPORT.md:186-187` (ears vs machine spans
  on synthetics) depends on which reading the owner applies consistently. The owner should
  pick one rule and state it in `human_notes` on the first such row; the agent must not
  silently choose.
- **D5 — Single-choice class overlaps (minor).** `premature_cut` absorbs wrong-final
  (`README.md:42-44`, notes convention), `babble_tail` is defined "after (or instead of)
  the intended content" (`README.md:47-48`) overlapping `repetition` (`README.md:49`).
  Mitigation exists ("pick the best fit and say why", `README.md:50-52`), so this is a
  known-forced-choice ambiguity, not a missing instruction. Mid-word truncation:
  end = duration is implied by `README.md:54-56` but never stated for a cut phoneme.
- **D6 — No in-sheet format contract (minor).** The class vocabulary, pause-range format
  (`start-end` separated by `;`), and 2-dp timing convention live only in `README.md:31-52`.
  The CSV has no data validation; free-text variants (`Complete`, `1.2 - 1.5`) will need
  mechanical normalisation at merge time. No human-label merger/validator exists in the
  package (directory listing: `merge_fixture_labels.py` merges machine passes only).
  Normalisation rules should be written down *before* labelling, by the coordinator.
- **D7 — Cosmetic (negligible).** M1-07 duration is `12.578` (3 dp) vs 2 dp elsewhere
  (inherited from `sf.info` rounding, `build_fixture.py:381`); arithmetic is unaffected.
  Manifest worker paths use `~/` shortening (`merge_fixture_labels.py:44-45`) — coordinator
  key only, resolvable on the worker.

**Task-1 verdict:** the fixture is complete and self-consistent; nothing needs regenerating.
Items D1–D3 are blinding weaknesses that the current protocol (`README.md` steps 1–2)
manages only procedurally. Whether to regenerate a provisional-free sheet before tomorrow
is the coordinator's/owner's decision; this report does not modify the fixture.

---

## 2. Task 2 — Word-timing preservation audit (pool build → manifest → training row → IPA)

### 2.1 Stage-by-stage evidence

| stage | what happens to `words[{word,start,end}]` | evidence |
|---|---|---|
| S0 source corpus manifest (`data_N/train_ipa.jsonl`) | **Present.** Row keys MEASURED on worker dgx (first row): `duration, path, transcript, transcript_orig, words`; sample word `{word: 'jˌuːˌɛsˈeɪ', start: 2.082, end: 2.402}`. | worker scan (this session); `build_g1_sidecar.py:279` source role |
| S1 pool build — base clean manifest | Timings **used to cut** prompt/target audio at the widest pause, then **dropped**: output row carries only `split{source_audio, source_duration, prompt_s, target_start_s, pause_s, words_prompt, words_target, ipa_full}`. Independent-prompt rows copied unchanged. | `build_clean_mls23.py:30-33` (load), `:46-62` (split search), `:68-72` (emit) — evidence copy at `reviews/20261204_independent/evidence/workerA/regression/enc_cond/build_clean_mls23.py` |
| S1′ pool build — r9 extension | Same rule/drop replicated for added rows: `words` filtered/validated (`:76-84`), widest pause chosen (`:86-95`), audio cut with margin (`:95-109`), emitted row has `ipa` suffix + split aggregates only (`:110-115`). No `words` field emitted. | `experiments/r9/v2/build_pool.py:76-115` |
| S2 G1 pool manifest (`r9pool7s/train.jsonl`) | **Absent.** MEASURED on worker dgx today: 11,412 rows; keys `filename,audio,ipa,language,duration,speaker,prompt_audio(11,012),self_prompt(11,012),split(11,012),source_corpus(8,958)`; **0 rows with `words[]`**; 11,012 rows carry `split` with keys `ipa_full,pause_s,prompt_s,source_audio,source_duration,target_start_s,words_prompt,words_target` (sample measured). | worker scan (this session) |
| S3 G1 sidecar builder | Timings **validated then discarded**. `_split_contract` requires `source.words` to be a list matching source IPA word-for-word (`:211-217` split rows, `:234-240` no-split rows) — fail-closed. Output row (`:354-376`) emits boundary metadata + counts + hashes **only; no timing fields**. `_boundary_metadata` uses `words` only for the orthographic token-count check (`:257-258`). | `experiments/prosody/build_g1_sidecar.py:211-217,234-240,248-265,354-376` |
| S4 prosody manifest builder | **Propagates the absence.** `copied = dict(row)` would pass a `words` field through if the pool had one, but the sidecar whitelist adds only `boundary_state,unannotated_reason,boundary_known,boundary_events,boundary_contract` (`:129-130`). A0/A1 manifests emitted byte-identical (`:159-167`). | `experiments/prosody/build_manifest.py:119-133,159-167` |
| S5 Track-S donor builder | **Dropped by whitelist** (independent second builder): source rows read as `path/duration/transcript` only, output rows `filename,audio,ipa,language,duration,speaker,split` — `words` never read even if the source row carried it. | `experiments/s1/build_dose.py:65-75,139-140` |
| S6 trainer / encoder input | **Never read.** `collate` consumes cached latents + precomputed packs only (`upbn/train.py:180-201`); `attach_boundary_events` re-attaches only boundary fields after audio caching (`upbn/train.py:140-162`); featurisation consumes `ipa` text + language (+ boundary kwargs only in typed mode, `upbn/train.py:479-485`); current acquisition trainer `pack_of` calls `featurize_texts([ipa],[lang])` with **no boundary kwargs and no timings** (`upbn/acquire3.py:605-613`). | code as cited |
| Recovery path (measurement only) | Timings are **re-joinable post hoc**: `boundary_gaps.py reference` slices target words from the joined source row via `split.source_audio` + `--source` (`target_word_times`, `experiments/prosody/boundary_gaps.py:301-324`; join at `:594-598`), failing closed on identity mismatch. This is how the M1 calibration got reference gaps without any pool change (DOCUMENTED `reviews/20261217_m1/REPORT.md:92-96`). | code as cited |

### 2.2 Exact drop stages

**Primary drops: S1/S1′ (pool build) and S3 (sidecar export).** S4–S6 propagate the
absence; they are not the cause. Concretely, per-word `start/end` survive a pool build
only as two aggregates (`prompt_s`, `target_start_s` — the cut points, with the
`min(gap/2, 0.1)` margin folded in, `build_pool.py:95,102`) plus the single split
`pause_s`. Every *internal* gap of the target fragment is unrecoverable from the pool row
alone; it exists only (a) inside the target waveform and (b) in the external `data_N`
source row reachable via `split.source_audio`.

The earlier finding "word timings discarded by builders" is therefore **CONFIRMED**
(MEASURED for S2 pool contents today; code-read for S1/S3/S5 drop points).

### 2.3 Minimal preservation patch — DESIGN ONLY (not implemented)

Cheapest correct locus is **S3 (a sidecar v2)**, reusing the already-validated exact-path
join — not S1 (pool rows are immutable G1-original inputs by contract,
`build_g1_sidecar.py:4-7`) and not S4 (it can only attach what S3 emits).

Proposed sidecar-v2 additions (new schema id, e.g. `upb-g1-recovered-sidecar/2`, old
sidecars untouched):

- `word_timings`: target-slice `[{word,start_s,end_s}]` converted to the **target-wav
  clock**: `start_s − split.target_start_s` (source-clock words minus the S1 cut point;
  `0` offset for no-split rows). The S1 margin is already inside `target_start_s`
  (`build_pool.py:102`), so no margin re-derivation is needed.
- `timing_source` (`data_N_words`), `source_words_sha256` (hash of the source `words`
  list, extending the existing `source_row_sha256` pattern at `build_g1_sidecar.py:362`),
  and optionally derived `gap_s` per inter-word pair (nullable).
- Validation: reuse the fail-closed contract already in `_split_contract` (count +
  identity vs IPA, `:211-217`) plus monotonicity/bounds checks mirroring
  `boundary_gaps.validate_word_times` (`boundary_gaps.py:129-156`). Any defect ⇒ row-level
  `timing_state=unavailable` with reason — **never** silent drop, never a fabricated zero.
- `build_manifest.py`: add `word_timings`/`timing_state` to the attach whitelist
  (`:129-130`) with the same shape validation it applies to boundary fields (`:74-99`).
  A0/A1 byte-identity preserved (both arms get identical timing fields).
- Trainer: **no change needed for measurement use** — `boundary_gaps.py` already prefers
  `row["words"]` when present (`boundary_gaps.py:305-310`), so sidecar-attached timings
  become directly consumable. A trainer change (`attach_word_timings` beside
  `attach_boundary_events`, `upbn/train.py:140-162`) is needed only if timings ever become
  a *model input* (§4 keeps them out of the input for v1).

Risks: (i) clock-offset error from `target_start_s` rounding (stored at 3 dp,
`build_pool.py:113-114`) — bounded by ≤0.5 ms, immaterial vs the 20 ms frame scale, but
must be stated; (ii) aligner bias heterogeneity — `data_N` word-end bias is documented at
+0.4…0.5 s on Common Voice material (`boundary_gaps.py:11-13`) while the M1 calibration
measured mean gap bias ≈ 0 on EN/FR subsets (DOCUMENTED contradiction,
`reviews/20261217_m1/REPORT.md:119-126`); preserved timings inherit whichever regime
applies per language until calibrated; (iii) multi-source joins — FR/MLS rows join via a
different source file than G1's `data_N` (M1 calibration joined 100/100 FR eval rows
word-for-word, DOCUMENTED `reviews/20261217_m1/REPORT.md:95-96`), so v2 must accept
multiple `--source` manifests keyed by exact path; (iv) storage is trivial (~5 words/row
× 11k rows); (v) the main scientific risk is misreading preserved timings as ground
truth — they are another machine aligner's output (M1 REPORT caveat 1, `:172-174`).

---

## 3. Task 3 — Punctuation/boundary flow into none-mode training rows

**Verdict: earlier finding CONFIRMED** ("punctuation never reaches none-mode model" +
"word timings discarded by builders", §2). Evidence, in flow order:

1. **Frontend strips punctuation before IPA (upstream drop).** Orthographic edge
   punctuation is stripped in word preparation (`audit_words_of`,
   `compare_g1_ipa_frontends.py:242-257`); pure-punctuation tokens are removed in the MIT
   normalisation trace (`normalize_mit_word`, `:185-190`); intra-word separators are
   removed by the IPA cleaner trace (`trace_ipa_clean`, `:161-163`). Punctuation survives
   only in `transcript_orig`, from which the sidecar later re-derives typed events
   fail-closed (`build_g1_sidecar.py:27-37,248-265`).
2. **Pool/training rows therefore contain no punctuation.** MEASURED today (worker dgx
   scan): **0/11,412** G1 pool rows have any of `.,;:!?…` in `ipa`. DOCUMENTED same result
   for MIT sidecar and eval manifests in `reviews/20261216_prosody_audit/REPORT.md:49-58`
   (not re-measured here except the G1 pool row above).
3. **Segmenter would keep punctuation if present — it is not the drop point.**
   `PUNCTUATION` set at `upbn/phonetics_v2.py:25`; `keep_punctuation=True` is the default
   in `SegmenterConfig` (`:179`), encoder config (`upbn/encoder.py:101`), segmenter
   property (`:128`), and trainer construction (`upbn/train.py:380,462`). With
   `keep_punctuation=False` tokens are dropped at `phonetics_v2.py:258-259`; no deployed
   contract audited uses False (DOCUMENTED `reviews/20261216_prosody_audit/REPORT.md:41`).
4. **Schema erases punctuation *type* in none mode (executed today).** Using the repo's
   pure `phonetics_v2`/`schema_v3` on the dev machine:
   `hɛlˈoʊ, wˈɜːld` ≡ `hɛlˈoʊ. wˈɜːld` ≡ `hɛlˈoʊ? wˈɜːld` ≡ `hɛlˈoʊ; wˈɜːld` ≡
   `hɛlˈoʊ! wˈɜːld` — **bit-identical** v3-`none` streams (and v2 streams); final
   `,` ≡ final `.` likewise. Presence differs (10 vs 9 segments). Code cause: every
   punctuation char sets the single `is_punctuation` bit (`schema_v3.py:133-134,220-221`;
   v2 `phonetics_v2.py:314,345`) and no type feature exists in the 129-dim base schema
   (`schema_v3.py:39-52,89-92`). Executed token trace (historical policy): the attached
   `,` segment itself carries `word_final=True` and steals it from `ʊ`
   (`phonetics_v2.segment_utterance`, `phonetics_v2.py:268-277`).
5. **None mode actively refuses typed fields.** `segment_feature_vector(..., boundary_mode="none", boundary_known=True)`
   raises `boundary_known requires boundary_mode='typed'` (executed today;
   `schema_v3.py:199-206`); encoder `featurize_texts` raises on boundary fields in none
   mode (`upbn/encoder.py:338-341`). Defaults are none: `upbn/encoder.py:102`,
   `upbn/train.py:95` (`--boundary-mode` default `"none"`); the current acquisition
   trainer passes no boundary kwargs at all (`upbn/acquire3.py:606`).
6. **Typed lane exists but is gated off the none-mode line.** `boundary_minor/major/question/exclamation + boundary_known`
   (5 extra dims, 129→134) require `boundary_mode="typed"` (`schema_v3.py:83-86,298-302`),
   which in turn requires `hybrid_v3` arm + `phonetic_word_boundaries` + a validated
   boundary receipt (`upbn/encoder.py:112-115`; `upbn/train.py:340-354`). A none-mode
   parent checkpoint cannot be resumed/forked into typed mode (mode-mismatch refusal,
   `upbn/train.py:412-415,443-450`). Prior causal evidence on the typed A1 arm is
   DOCUMENTED NEGATIVE-for-tested-form for pause *relocation*
   (`reviews/20261216_prosody_audit/REPORT.md:68`).

Precision note (partial refinement, not a refutation): "never reaches the model" is exact
for **type** and for **deployed training rows as built**. If punctuation were injected
into a none-mode IPA string at inference, the token *would* enter the stream as an
off-manifold `is_punctuation` segment (presence≠type) — an artefact to avoid interpreting
as prosody control (DOCUMENTED `reviews/20261216_prosody_audit/REPORT.md:157`).

---

## 4. Design proposal — cheapest typed-boundary input for the existing none-mode model (DESIGN ONLY)

### 4.1 Principle

Do not buy a new architecture lane to learn a pause. The none-mode encoder already
accepts punctuation *segments* (`keep_punctuation=True` end-to-end, §3.3); it only lacks
(sa) any punctuation in training IPA and (sb) type distinctions. The cheapest learnable
signal is therefore **presence of one pause segment at word-final position**, with the
*type* information carried by acoustics (measured gaps), not orthography. This is also
`PLAN.md` level (2) — "punctuation kept as tokens in the phone sequence … with the pause
it corresponds to left in the target audio" (`PLAN.md:170-172`, DOCUMENTED) — with the
token *derived from measured gaps* instead of from orthographic punctuation, which is
what makes it language-independent (no per-language G2P/punctuation table, no orthography
requirement; works for unpunctuated transcripts).

Rejected for v1: (a) enabling the typed lane — requires encoder width 129→134, a fork
(refused for none-mode parents, `upbn/train.py:412-415`), a receipt, and the only causal
test so far was relocation-negative (DOCUMENTED, §3.6); (b) orthographic punctuation
tokens — reintroduces per-language frontend/punctuation conventions and the type-erasure
above means `,`/`.`/`?` would still collapse to one bit, buying nothing over a single
pause token; (c) continuous gap-duration features — no input channel exists in none
mode, and serving has no timings to supply.

### 4.2 Representation (v1, binary)

- **Token:** attach a single punctuation character (`,`) to the IPA word after which a
  major pause occurs: `…wˈɜːld, nˈɛkst…`. Attached (not standalone) keeps the whitespace
  word count unchanged, preserving every word-identity join (encoder typed-contract
  count check `upbn/encoder.py:347-349`; `boundary_gaps` word/IPA identity checks
  `boundary_gaps.py:345-347`) and the segmenter's `word_final` behaviour stays identical
  train/inference under the parent's existing policy (historical: the comma segment
  carries `word_final`; MEASURED §3.4 — a known confounder to ablate only if v1 fails).
- **Derivation:** from preserved word timings (§2.3 sidecar v2), compute inter-word gaps
  on the target fragment; mark `pause_after[i]=True` iff `gap_s ≥ T` with **T = 0.30 s
  for v1** — the B2 edge, the only class the M1 calibration found usable now (recall ≥97%,
  precision ≥87% vs `words[]` on EN/FR; DOCUMENTED `reviews/20261217_m1/REPORT.md:149-150,169`).
  B1-range tokens are **not** emitted in v1: the 0.10 s edge is unreliable (72% agreement,
  flips concentrated within ±50 ms; REPORT:170-171) and FR gaps cluster near it
  (REPORT:147-150). Continuous `gap_s` is still stored in the sidecar for analysis;
  only the dichotomy enters the IPA string. **T must be re-set from the owner's M1 labels**
  (estimands 1–2, REPORT:176-180) before any training run — if the human edge sits above
  0.30 s, v1's token threshold follows the humans, not the provisional Neon edge.
- **Unknown ≠ absent:** rows without validated timings get **no tokens and
  `boundary_known=[False]*n`** (sidecar semantics, `build_g1_sidecar.py:255-265`;
  `boundary_gaps._boundary_labels` keeps unknown as `None`, `boundary_gaps.py:159-188`).
  A row with timings but no B2 gap is a true negative (known, no token).
- **Languages gate:** emit tokens only for languages with a calibrated measurement cell
  (EN/FR today; `boundary_gaps.py:24-27` — "read gaps only where the recogniser cell is
  calibrated"). Other languages: `unknown`, never negative. This is a measurement gate,
  not a per-language representation.
- **Arms:** hybrid_v3/flat_v2 parents only (feature-based featurisation; the comma
  segment's vector already exists). `atomic_fixed` parents are excluded in v1: their
  vocabulary is built from corpus tokens (`upbn/encoder.py:213-216`) and a never-seen
  comma segment would be UNK unless the vocab is extended — a separate change.

### 4.3 Data fields required

| field | source | status |
|---|---|---|
| `word_timings` (target-clock start/end per word) + `timing_state` | sidecar v2 (§2.3) from `data_N words[]` via existing exact-path join | design only; join already validated fail-closed (`build_g1_sidecar.py:211-217`) |
| derived `pause_after`/`gap_s` per word + threshold version `T` + aligner/source hashes | computed at sidecar-build time, stored beside timings | new derived fields; thresholds recorded in receipt (cf. `boundary_gaps.py:750-754` constants pattern) |
| training-row IPA with attached `,` at marked sites | manifest-builder transform (new, receipted; pool IPA itself immutable) | the *only* training-input change in v1 |
| serving contract | caller supplies IPA *with* pause tokens (serving already takes an IPA string) | no encoder change; models without v1 training must never be fed tokens (off-manifold, §3 precision note) |

No new audio, no new alignment model, no per-language tables. The audio already contains
the pauses (they were never removed — only their labels were); v1 merely stops hiding
their positions from the input.

### 4.4 Discriminating experiment sketch (pre-register before any run; coordinator queues)

- **Arms (matched continuation from the same parent, same steps/order/seed panel):**
  **A** control — IPA unchanged. **B** pause-token — IPA with `,` attached at derived
  B2 sites (T per §4.2, re-set from M1 human labels if available). **C** shuffled-token
  control — same token count per row at random word-final sites (site-specificity control;
  the A1 suite's lesson is that token *presence* effects must be separated from *site*
  effects). Steps/budget fixed in the track document before the run (short continuation
  scale per `PLAN.md:173-176` DOCUMENTED ~1 GPU-h class; exact figure set by coordinator,
  not estimated here).
- **Panel:** items with ≥1 reference B2 gap and ≥1 matched control site (no token, similar
  word position/length), languages with calibrated cells only (EN/FR first), seeds
  {11, 29, 47} fixed (seed variance dominates timing behaviour; DOCUMENTED
  `reviews/20261216_prosody_audit/REPORT.md:68,141`).
- **Primary metric:** `boundary_gaps.py generate --mode forced` continuous `gap_s`
  (never the B-class alone, never the RMS envelope) at token sites minus control sites,
  paired within item (`boundary_gaps.py:406-435` forced path; coverage ≥0.95 gate
  `:418-421`; abstentions counted per language, never pooled away). Secondary: B2
  recall/false-alarm of generated gaps vs reference gaps; `sec_per_phone_ratio` at
  pre-boundary words (`boundary_gaps.py:228-232`); end-of-speech behaviour unchanged
  (trailing-silence class vs M1 human classes once labelled).
- **Pre-registered success/failure:** success = B−A site-vs-control gap difference ≥ δ
  (δ fixed pre-run; suggested δ = 0.15 s as a starting proposal for the coordinator to
  set, *not* a finding) **and** B−C difference ≥ δ/2 (site specificity), with coverage
  abstentions reported. Token present but gaps unmoved ⇒ NEGATIVE-for-tested-form
  (token learned as segment identity, not pause instruction — the A1 relocation failure
  mode). Gaps move everywhere ⇒ global rate effect, not site control. Either failure
  falsifies the *representation*, not the pause hypothesis in general.
- **Human gate:** once M1 labels exist, re-score token sites against
  `human_pause_positions_s` (perceived pauses) — the estimand the whole calibration was
  built for (`reviews/20261217_m1/REPORT.md:176-185`). Until then all gap claims are
  machine-vs-machine and must be labelled provisional.

### 4.5 Risks specific to this design

Aligner-bias regime per language unresolved (§2.3 risk ii — a token derived from a
+0.4 s-biased aligner would mark non-pauses); `word_final` stealing by the comma segment
under the historical policy (§3.4) confounds "pause instruction" with "flagged final
segment" — C-arm controls partially separate these; B1 pauses (0.10–0.30 s) are
deliberately untokenised in v1, so the model may learn "no token ⇒ no pause" too
strongly — retention/EOS checks in the panel must include B1 sites as known-negatives,
not ignorable ones; inference-time token supply is a caller contract change that must be
versioned with the checkpoint, or old checkpoints will be fed off-manifold commas.

---

## NOT verified (explicit)

- **No listening in this session.** Audio was verified by headers/hashes only (durations,
  sample rates, channels, sha256). Splice/cut artefacts, audibility of tails, and all
  perceptual classes remain the owner's M1 task (DOCUMENTED not-auditioned status:
  `reviews/20261217_m1/REPORT.md:192-194`).
- **Who built `data_N words[]`, with which aligner/version, is not in this repo** (no
  builder creating `words[]` was found; builders consume an external `WORDS_JSONL`).
  Only the first worker row's keys/sample were inspected today; full-corpus timing
  quality/coverage per language was **not** re-measured.
- **`v3a_train_ipa.jsonl` (Track-S source) row fields on the worker were not inspected
  today**; `build_dose.py` drops `words` by whitelist regardless (`:75,139-140`), but
  whether its source even carries `words[]` is DOCUMENTED-only (night-acq report lists
  `path/duration/transcript+transcript_orig`).
- **Deployed parent checkpoints' `boundary_mode` values were not re-read today**; the
  none-mode status of G1/A0/ANCHORXL2K parents is DOCUMENTED
  (`reviews/20261216_prosody_audit/REPORT.md:65`), supported here only by code defaults
  (`upbn/encoder.py:102`, `upbn/train.py:95`) and `acquire3`'s kwarg-free featurisation.
- **`train_cpe_distill.cache_audio_rows` (imported at `upbn/train.py:367`) was not read**;
  claims about the trainer rest on `collate`/`attach_boundary_events`/featurisation
  call sites in `upbn/train.py` itself, which are sufficient for the input-side verdict
  but do not certify the cache's key whitelist.
- **Per-language calibration beyond EN/FR is untouched** (cs/it/sw/xh/yo/rw forced-mode
  abstentions and aligner bias; DOCUMENTED `reviews/20261217_m1/REPORT.md:199-200`).
- **No GPU-hour estimate is asserted** for §4.4; sizing is the coordinator's pre-run
  decision. The δ = 0.15 s suggestion is a proposal for pre-registration, not evidence.
- Fixture defects D1–D7 are **reported, not fixed** (scope: no edits outside this dir).
  Whether the owner labels on the current sheet or a provisional-free regenerate is a
  coordinator/owner decision before tomorrow's session.
