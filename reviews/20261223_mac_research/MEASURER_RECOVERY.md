# §69/69b/69c acoustic measurer — root-cause and recovery analysis (2026-12-23, local)

Scope: why the lv60 CTC measurers failed calibration, what is actually broken,
and how to recover a §69d measurer plus a blind human A/B fallback. Local-only
analysis on the development Mac: no DGX access, no model downloads, no edits
outside this file. Small CPU probes on stored JSONs and on the locally present
STIT source were run for this note.

Evidence labels used throughout:

- **MEASURED** — read from a named file in this checkout or in the local STIT
  checkout, or recomputed from stored outputs (command/output cited).
- **INFERENCE** — deduction from MEASURED facts; the discriminating check is named.
- **HYPOTHESIS** — plausible, untested; a check is named for each one.

## 0. Bottom line

1. **Primary cause (MEASURED in local source, deployment identity INFERENCE): a
   state-encoding mismatch.** `stit.ctc_tail.viterbi_states` returns *phone
   indices* (`-1` for blank, `0..L-1` for phones). All four UPB consumers
   (`acoustic_leg.measure_wav`, `acoustic_probe69.segment_features`,
   `acoustic_probe69c.segment_features`, `sweep69c` span extraction — and
   `freerun_decomp71b` for the last phone) instead test `s == 2*j+1`, i.e. they
   expect *raw extended-state* indices. Consequences, all matching the stored
   outputs quantitatively: ~50% of vowel spans are empty by construction
   (observed 1816/3621 = 50.2%); surviving "segment" features are frames of
   phone `2j+1`, not phone `j` (wrong-phone features → LDA AUC ≈ chance);
   the §69 span contrasts and total-LL score the wrong phones/frames
   (anchor calibration failure expected under the bug, so the receipt's
   "recogniser is not calibrated for PT nasal vowels" is **not established**);
   and in Part A the final-phone test can never pass, so `complete` was
   impossible by construction (observed 0 completes in both panels) and the
   §71b architectural trigger fired vacuously.
2. **Secondary cause (MEASURED from stored outputs + literature): CTC
   peakiness.** Even with the encoding fixed, wav2vec2 CTC Viterbi spans cover
   only the 1–2 peak frames per phone (blank-dominated posteriors). Segment-mean
   over labelled frames only is then a 1-frame sample at 20 ms shift. This
   explains `span_len_median = 1` among survivors and `mean == centre3`
   exactly. The fix is neighbourhood/posterior-weighted pooling (§3), not a
   different layer.
3. **Tertiary, independent cause (MEASURED): lv60 vocabulary coverage.** Most
   PT nasal vowels have no lv60 token, so any utterance containing one abstains
   at `map_phones` (6/15 §69 pairs unmapped; Part A abstain 65% PT / 35% PV).
   This survives the bug fix and caps coverage; §69d needs either an IPA
   recogniser whose inventory emits PT nasal vowels, or a measurer that does
   not need nasal tokens on the real-speech side (DSP arm, §3 F-C).
4. **Not the cause: 20 ms frame rate, and (untested) representation/layer.**
   PT vowels span 3–12 frames acoustically at 50 fps; the grid is adequate for
   windowed pooling. The §69c layer ranking is void (it ranked layers on
   wrong-phone features), so "no layer works" is not evidence about lv60
   representations.
5. **Verdicts affected:** §69/69b/§69c INCONCLUSIVE-measurer stands as a safe
   no-claim outcome, but the *reason* recorded for it is superseded; the §69c
   sweep AUCs are invalid as front-end evidence; the §71b Part A trigger
   (`decomp_trigger.json`, pt early-omission 1.0) is invalid and must not be
   cited until the fixed rerun. §70 correctly remains blocked. §68
   (representation-leg result) uses a different code path and is untouched by
   this finding (not re-verified here; see NOT-verified).

The single most important next step is a minutes-long discriminating check on
a worker (D0 in §3.4): hash the deployed `ctc_tail.py` and run a synthetic
sustained-posterior probe through the deployed span code. Everything else in
this note assumes D0 confirms the bug is live on the workers (INFERENCE from
the pin record; see §1.4).

## 1. Why the spans collapse: code reading

### 1.1 What `viterbi_states` returns (MEASURED)

STIT source present on this machine at
`~/source/personal/mynah-stit/src/stit/ctc_tail.py` (local HEAD `7f9641f`;
the UPB pin `8b9631f` is in the same repo and its blob was inspected directly;
§1.4). `viterbi_states(logp, targets, blank, k=None)` (lines 115–146):

- Builds the standard blank-expanded sequence `ext` of length `S = 2L+1`:
  even states are blank, state `2j+1` emits target `j`.
- Viterbi DP with stay / `+1` / `+2` transitions; the `+2` skip (skipping the
  intervening blank) is allowed only into odd states `s ≥ 3` whose label
  differs from the previous label (lines 126–128) — the ordinary CTC rule.
  There is **no duration prior and no transition penalty** (INFERENCE from
  code: none present).
- Returns `[(-1 if s % 2 == 0 else s // 2) for s in path]` (line 146):
  **blank → `-1`, phone state `2j+1` → phone index `j`**. The docstring says
  exactly this: "list of label positions per frame (index into targets, or -1
  for a blank frame)".
- STIT's own consumer handles it correctly: `verify()` line 271 does
  `ext_ids = [blank if s < 0 else tg[s] for s in vit]`. STIT's test
  `test_viterbi_states_cover_every_label_in_order` asserts labels `0..3` in
  order (MEASURED from `tests/test_ctc_tail.py`).

### 1.2 What the UPB consumers test (MEASURED)

Every UPB span extraction in `reviews/20261223_a2acoustic/` tests the raw
extended-state value against the phone-index path:

| Consumer | Test | Effect under phone-index path |
|---|---|---|
| `acoustic_leg.py:82` `measure_wav` | `s == 2*j+1` (host/mod span contrasts) | frames of phone `2j+1` scored as phone `j`; empty if `2j+1 ≥ L` |
| `acoustic_leg.py:57-59` `_path_score` | `lp[t, ext[s]]` for `s` in path | `s=-1` → `ext[-1]` (final blank; right id by coincidence, since every blank state emits the same blank id); `s=j` → `ext[j]`, i.e. blank/phone alternating wrong tokens → total-LL `M` scores a garbled path |
| `acoustic_probe69.py:56` `segment_features` | `s == 2*j+1` | LDA features = hidden states of phone `2j+1` frames, labelled with phone `j`'s nasal/oral label |
| `acoustic_probe69c.py:47` `segment_features` | `s == 2*j+1` | same (inherits the bug; never ran — no front-end locked) |
| `sweep69c.py:109` | `s == 2*j+1` | same; plus `span_lens` recorded only for survivors |
| `freerun_decomp71b.py:71` | `s == 2*(len(ids)-1)+1` | max path value is `L-1 < 2L-1` for `L ≥ 2` → `last` always empty → always `omission` when alignment succeeds |

Search confirmation: `2*j+1` occurs exactly at the four sites above in this
directory (MEASURED, `muse.search`); `freerun_decomp71b.py:71` uses the
spaced form `2 * (len(ids) - 1) + 1` (MEASURED by reading).

### 1.3 Local reproduction (MEASURED, this session, CPU, synthetic posteriors)

Sustained (non-peaky) synthetic log-posteriors, `T=60`, `L=5` phones each
sustained 12 frames, run through the local STIT `viterbi_states` and the
consumer test `s == 2*j+1`:

```
viterbi_states return: [0]*12 + [1]*12 + [2]*12 + [3]*12 + [4]*12
  phone j=0: consumer(2j+1) -> frames of phone 1 (12 frames) | correct(j) -> 12
  phone j=1: consumer(2j+1) -> frames of phone 3 (12 frames) | correct(j) -> 12
  phone j=2: consumer(2j+1) -> [] EMPTY                       | correct(j) -> 12
  phone j=3: consumer(2j+1) -> [] EMPTY                       | correct(j) -> 12
  phone j=4: consumer(2j+1) -> [] EMPTY                       | correct(j) -> 12
```

So even with perfectly sustained posteriors the consumer (a) misattributes
features two phones downstream for early phones and (b) returns empty spans
for every phone with `2j+1 ≥ L`, i.e. the second half of every utterance.
For vowels distributed over positions this predicts ≈50% empty spans —
observed in `sweep69c_out.json`: `empty_span 1816`, kept segments `1805`,
attempts `3621`, empty rate **50.2%** (MEASURED recompute). It also predicts
the §69b pattern "empty_span 4 per source, the same 4 items across all
sources" (`acoustic_probe_out.json` reasons, MEASURED): whether the target
phone is empty depends only on its position `j` vs `L/2`, not on the audio —
hence identical across clean/C9/C2/C1/C3.

A second synthetic probe (peaky posteriors: blank 0.85 on most frames, one
0.92 peak frame per phone, true phone blocks of 10 frames) gives Viterbi
phone spans of exactly 1 frame each with 90/100 blank frames, while sustained
posteriors give 10-frame spans (MEASURED this session). This is the CTC
peakiness mechanism quantified in §2.2: it acts on top of the encoding bug
and explains why survivors have `span_len = 1`.

### 1.4 Deployment identity: pinned version has the same convention (MEASURED + INFERENCE)

- UPB pin record (`docs/PINS.md:14`, `STATE.md:1118`): STIT on both workers is
  `8b9631f3df872982909d914f60b2b949442844ff` at `~/upb-runtime/stit/current`
  (MEASURED as a record; worker state itself NOT verified from this Mac).
- The `8b9631f` blob of `src/stit/ctc_tail.py` in the local STIT repo returns
  the identical phone-index line (MEASURED via `git show 8b9631f:...`, lines
  115–146 identical in the relevant part), with the same docstring. Ancestry:
  `bc5454b` (which introduced both the function and the phone-index return,
  blame MEASURED) is an ancestor of `8b9631f`; the return line is unchanged
  through `18358ce` and `485ab2a` to local HEAD. INFERENCE: every STIT
  revision containing `ctc_tail` uses the phone-index convention, so the
  mismatch is in the UPB consumers, not in a STIT version skew — *provided*
  the deployed trees match the pin and the deployed UPB scripts match this
  checkout. Both provisos are checkable in minutes (D0, §3.4) and are listed
  as NOT-verified. If D0 refutes either proviso, the ranking in §2 changes
  and the hunt moves to the worker-side diff; the peakiness analysis (§2.2)
  and the §69d design (§3) remain necessary either way.

### 1.5 `map_phones` and vocabulary coverage (MEASURED code; coverage list NOT-verified)

`map_phones` (lines 165–236) maps canonical phones to recogniser ids under
explicit rules tried in order: `exact`, `equiv` (explicit table; empty list =
declared drop), `unlength` (`ː` removed), `split` (longest-match
decomposition into tokens), and `strip_marks` (off by default). Tokens and
phones are compared in NFC. Any phone matched by a non-`exact` rule is
recorded in `collapsed` (position checkable, contrast not); any phone with no
rule match lands in `unmapped`, and all UPB callers abstain on
`unmapped`/`dropped`/`collapsed`.

Implications for PT nasal vowels (INFERENCE from code, to be confirmed
against the deployed `vocab.json`):

- A precomposed nasal vowel (`ã`, `ẽ`, `ĩ`, `õ`, `ũ`, …) is a single NFC
  character. `split` requires `len(p) > 1`, so it maps **iff** the exact glyph
  is a token; otherwise it is `unmapped`.
- A combining spelling (`a` + U+0303) has length 2, so `split` is tried: the
  longest-match finds `a`, then the lone combining tilde is not a token, so
  the whole split fails → `unmapped` (unless the two-codepoint sequence
  itself is a token, again an exact-vocab question).
- `strip_marks` would merge nasal→oral (contrast destroyed) and is off; even
  on, the consumers abstain on `collapsed`, so it cannot rescue coverage.

Stored evidence (MEASURED): §69 coverage 8/15 scored pairs with 6 abstaining
on unmapped PT nasal phones and 1 dropped (`ACOUSTIC_LEG_RECEIPT.md` §69;
`docs/SUPERVISED_TRACK.md` §69 amendment). §69b: 7/15 pairs
`unmapped_or_dropped`. Part A: alignment abstains on 64/98 PT items and
68/193 PV items (`decomp_trigger.json`) — consistent with frequent unmapped
phones in PT IPA (nasal vowels and other PT-specific symbols; the exact
offenders are NOT-verified without the vocab and per-item IPA). Conversely,
58 nasal segments *did* survive exact-only mapping in the sweep, so the lv60
vocab emits at least some nasal-vowel tokens seen in the pool (INFERENCE;
which glyphs, NOT-verified). Net: coverage is partial and biased — utterances
and pairs whose nasal phone happens to be in-vocab survive; the rest abstain.
This is independent of the encoding bug and persists after the fix.

The rejected fallback (§69 receipt: `xlsr-53-portuguese` grapheme snapshot)
failed for the opposite reason — an orthographic inventory cannot express
the IPA nasal/oral contrast at all (MEASURED as recorded). §3 F-D therefore
specifies an *IPA-phone* inventory as the eligibility requirement.

### 1.6 Frame rate vs phone durations (MEASURED grid; durations INFERENCE from literature)

- lv60 frame shift is 20 ms (320 samples @ 16 kHz, 50 fps): stated in
  `freerun_decomp71b.py:74-75` (MEASURED) and standard for wav2vec2's
  320× convolutional downsampling (literature, §5).
- PT oral vowels are systematically shorter than nasal vowels and oral
  diphthongs (`V < VG = VN` in European Portuguese; nasalised vowels ~48%
  longer than oral counterparts in São Tomé Portuguese; BP nasal vowels
  described as long/diphthong-like with oral, nasal and murmur phases —
  literature via web search, §5 references). INFERENCE on frame counts:
  oral vowel ≈ 60–120 ms → **3–6 frames**; nasal vowel ≈ 120–250 ms →
  **6–12 frames** (exact pool values NOT-verified; measure in D1).
- Healthy Viterbi labelled spans would still be far shorter than acoustic
  durations under peaky posteriors (§2.2), but the *grid* supports them:
  20 ms is not the bottleneck. A ±2-frame peak window (100 ms) covers a
  typical vowel nucleus; a ±3–4-frame window covers a nasal vowel.

## 2. Diagnosis: representation, resolution, blank handling, alignment, or protocol?

### 2.1 Quantitative re-reading of the stored outputs (MEASURED recomputes)

From `sweep69c_out.json` (recomputed this session):

- Segments kept 1805 (nasal 58, 3.2%); `empty_span` 1816; `align_abstain` 138
  (utterances). Vowel attempts 3621; empty rate **50.2%** — the bug signature
  (§1.3), not a generic "alignment is hard" rate.
- `span_len_median = 1`, `span_len_p10 = 1` (only these two statistics were
  stored; the full distribution cannot be recomputed without audio — §2.3).
- `mean` vs `centre3` AUCs are **bit-identical at all six layers**
  (differences 0.0; MEASURED). From `sweep69c.py:118-120`: `centre3` pools
  `frames[max(0,c-1):min(len,c+2)]` with `c=len//2`; for `len ≤ 3` this is the
  whole span, so identity at every layer proves **every kept span has
  length ≤ 3** (MEASURED deduction). Under the bug these are spans of phone
  `2j+1`; length ≤3 is then the peakiness of §2.2 acting on the wrong phone.
- AUCs: L6 0.579, L8 0.544, L10 0.554, L12 0.529, L16 0.545, L20 0.522; best
  per-pair 0.629 (L6, pair `ɐ`, n=75). Only pair `ɐ` reached the n≥30 held
  threshold for per-pair reporting; held nasals total ≈16 of 509 held
  segments (58 × 509/1805, INFERENCE on split proportions; exact per-split
  nasal counts NOT stored). With features taken from phone `2j+1` and labels
  from phone `j`, near-chance AUC is the expected outcome (INFERENCE);
  residual signal above 0.5 is plausibly utterance/speaker context bleeding
  through transformer contextualisation and neighbouring-vowel correlation
  (HYPOTHESIS; discriminated by D1).
- From `acoustic_probe_out.json`: coverage 4/15; empty-span abstentions hit
  the same 4 pairs under all six sources (position-determined, §1.3);
  `unmapped_or_dropped` 7. Among the 4 scored pairs, `G = M(clean_mod) −
  M(clean_host)` is positive in 2/4 (−1.69, +8.63, +2.93, −18.14 LDA units)
  and `C1−C9` positive in 3/4 — recorded descriptively in the receipt and
  correctly not claimed. Under the bug these numbers score phone `2j+1`
  features with an LDA trained on similarly shifted features; they are not
  evidence in either direction (MEASURED code path; values themselves
  MEASURED from JSON).
- From `decomp_trigger.json` / `decomp_pt.json` / `decomp_pv.json` (MEASURED):
  PT `abstain 64, omission 34, complete 0` (n=98 in the trigger file; the
  rows file stores n=100 with 65/35 — a 2-item bookkeeping difference,
  immaterial here); PV `abstain 68, omission 125, complete 0` (n=193; rows
  file 71/129, n=200). Zero completes with the `2L−1` test (§1.2) is the bug
  signature: every uncensored item is `omission` by construction, so
  "early_omission fraction 1.0 (30/30 classified)" carries no information
  about terminal-phone realisation. The energy-based parts of Part A
  (speech bounds, `fr_offset`, `tail_lag` from `stit.speech_bounds`) do not
  use `viterbi_states` and are unaffected (MEASURED code reading).

### 2.2 CTC peakiness: the second, real effect (MEASURED mechanism; rate HYPOTHESIS for this pool)

Wav2vec2 CTC posteriors are famously peaky: the torchaudio forced-alignment
tutorial warns that a token's probability spike "may cover only one or two
frames rather than its full duration, and blank frames make word edges
ambiguous" (literature, §5). Independent aligner reports put labelled-frame
coverage at 14–21% of the timeline (literature, §5). Mechanism in this code:
the Viterbi DP (§1.1) has no incentive to extend a phone state across frames
where blank has higher posterior; the best path rides each phone's peak for
1 frame and spends the rest in blank states. The consumers then pool *only*
labelled frames (`s == j` after the fix), discarding the blank frames that
acoustically belong to the vowel. Two consequences:

- Even bug-fixed, `segment-mean over Viterbi span` ≈ single-frame sampling:
  high variance, sensitive to ±1-frame jitter, and `centre3` still ≈ `mean`.
  The §69c receipt's "segment-mean features are single-frame CTC-peak
  samples" is correct about the symptom but attributes it solely to span
  extraction; it does not mention that half the spans were the wrong phone's.
- Blank frames are not silence: between two phone peaks, the blank run
  covers the vowel's steady state, transitions, and coarticulation —
  exactly where nasalisation cues (murmur energy, formant bandwidth changes)
  live. Discarding them throws away the signal the probe needs (INFERENCE;
  tested by F-A/F-B in §3).

Discriminating check (D1, §3.4): after the encoding fix, record the full
`span_len` distribution and blank fraction per utterance. Prediction under
this hypothesis: median span 1–2 frames, blank fraction ≳70% of speech
frames, yet peak-window/FB pooling (§3) recovers AUC if the representation
carries nasality. Falsifier: bug-fixed spans already median ≥4 frames on
real PT (sustained posteriors) — then peakiness is not operative here and
plain segment-mean suffices.

### 2.3 What can and cannot be recomputed without audio (MEASURED limits)

Recomputable from stored JSONs alone (done above): empty-span rate, kept/
nasal counts, AUC table and mean≡centre3 identity, per-pair coverage,
anchor/steered descriptive signs on the 4 scored pairs, Part A class counts.

Not recomputable without the DGX wavs + lv60 weights (no downloads allowed
here): full `span_len` distribution (only median/p10 stored, both 1);
per-position empty rates (would confirm the `j ≥ L/2` signature directly);
blank fraction and posterior entropy/peakiness on real PT; which nasal
glyphs the lv60 vocab contains; per-split (train/held) nasal counts; any
re-scoring under a fixed extractor. Each is a D0/D1 output (§3.4), all
CPU-runnable on a worker.

### 2.4 Ranked causes with discriminating checks (all CPU, no DGX generation)

| Rank | Cause | Evidence | Discriminating check (CPU) | Predicted outcome if cause is operative |
|---|---|---|---|---|
| 1 | **Protocol/implementation: state-encoding mismatch** (`s == 2j+1` vs phone-index path) | MEASURED code (§1.1–1.2); synthetic repro (§1.3); 50.2% empty rate; same-items empty across sources; 0 Part-A completes | D0: hash deployed `ctc_tail.py`; synthetic sustained-posterior probe through deployed span code; per-position empty rate on real PT | D0 probe returns `[]` for `j ≥ L/2`; real-PT empty rate ≈0 for `j < L/2`, ≈100% for `j ≥ L/2` (before fix) |
| 2 | **Alignment/blank handling: CTC peakiness** (labelled spans 1–2 frames; blank runs discarded) | MEASURED (survivor spans ≤3 via centre3 identity; synthetic peaky probe); literature (§5) | D1: bug-fixed rerun recording full span distribution + blank fraction; F-A/F-B pooling comparison (§3) | Median span 1–2, blank ≳70%; window/FB pooling AUC ≫ plain-mean AUC |
| 3 | **Vocabulary coverage** (lv60 lacks most PT nasal vowels) | MEASURED counts (6–7/15 pairs; Part-A abstains); code analysis §1.5 | D0 vocab dump: list PT nasal glyphs present/absent in deployed `vocab.json`; count pool utterances abstaining per nasal glyph | Panel/pool nasals mostly absent → coverage cap even after fix; motivates F-C/F-D |
| 4 | **Power/imbalance** (58 nasal segments; ≈16 held; per-pair gates vacuous except `ɐ`) | MEASURED counts (§2.1) | Count nasal segments per (pair × split) in D1; power table for AUC gates | Most pairs n<30 held even after fix → pool enrichment needed (gates unchanged, §3.2) |
| 5 | **Temporal resolution** (20 ms grid) | MEASURED grid; INFERENCE durations (§1.6) | D1 span/window analysis: does ±2-frame window (±40 ms) contain the vowel nucleus? Compare windows ±1/±2/±3 in F-A | Window pooling works at 20 ms → resolution exonerated; only boundary precision (±20 ms) remains, acceptable for vowel-quality features |
| 6 | **Representation** (lv60 layer choice) | UNTESTED — §69c ranking void under rank-1 bug; literature suggests phonetic peaks exist (§5); UPB's own encoder probes mark PT nasals strongly (`FINDINGS.md`, different stack) | D1/D2: layer sweep *after* fix (layers {6,8,10,12,16,20} retained for comparability, then narrowed) | Some layer passes AUC gates → representation exonerated; all fail with healthy spans → representation genuinely insufficient → F-C/F-D |

Explicitly not ranked as causes: the LDA classifier itself (shrinkage-auto is
adequate for a first probe; swapping classifiers before fixing features would
be HYPOTHESIS-chasing), and the §69 total-LL formulation as such (it was fed
a garbled path by `_path_score`, §1.2; retest after encoding fix before
judging the formulation).

### 2.5 Retrospective impact (REVIEW_POLICY dispositions)

- §69 verdict INCONCLUSIVE-measurer: **stands as no-claim** (fails closed,
  safe direction), but the recorded reason "recogniser is not calibrated for
  PT nasal vowels" is **SUPERSEDED** — the calibration test measured the
  wrong phones under a garbled path. Do not cite it as recogniser evidence.
- §69b held-out AUC 0.529: **INVALID** as front-end evidence (wrong-phone
  features). The "measurer fails before any synthetic-speech question arises"
  inference does not follow.
- §69c sweep (all AUCs, layer ranking, "no front-end locks"): **INVALID** as
  front-end evidence for the same reason. Its span-collapse diagnosis is
  partially correct (peakiness) but incomplete (encoding bug dominant for
  the empty rate). The hardened `decide69c` rule itself is unaffected
  (pure decision logic; unit tests in `tests/test_acoustic_leg69.py` cover
  it, MEASURED by reading — tests do not exercise span extraction, which is
  why the bug survived: no test fed a real `viterbi_states` path into
  `segment_features`/`measure_wav`; INFERENCE, checkable by adding the D0
  synthetic test).
- §71b Part A trigger (`decomp_trigger.json` pt early-omission 1.0 →
  `trigger_fired: true`): **INVALID**. `complete` was impossible (§1.2);
  the ≥50% fractions are vacuous. Any architectural progress-readout
  conclusion drawn from it must be withdrawn pending a fixed rerun. The
  speech-bounds/`fr_offset`/`tail_lag` descriptors remain usable (INFERENCE
  from code separation, §2.1).
- §70 block: **remains correct** (no SUPPORTED-acoustic under any reading).
- §68 representation-leg SUPPORTED-directional: different code path
  (`probe_frozen`); **not assessed here** (NOT-verified in this note).
  Recommendation (not executed here — this note writes only this file):
  ledger entries S69-01…S69-03 and the Part-A trigger record get superseding
  notes pointing here, per house rule "keep the failed verdict and append
  the corrected one".

## 3. §69d measurer design (preregistration-ready sketch; gates unchanged)

Design principle: fix the encoding bug first (it is not a "front-end
candidate", it is a correctness prerequisite), then discriminate
peakiness/pooling/representation/vocabulary on **real speech only** with the
§69c gates verbatim. No gate is lowered anywhere in this section.

### 3.1 Fixed front-end set (locked before any generated wav is scored)

All front-ends share: bug-fixed span extraction (`s == j` on the phone-index
path; `_path_score` rewritten to index `tg[s]`/`blank` explicitly), the same
speaker-disjoint split (speaker md5 %3, identical to §69c for comparability),
the same classifier (LDA, `solver="lsqr"`, `shrinkage="auto"`, 1024-d hidden
features as in §69b/69c), and the same health diagnostics (full `span_len`
distribution, blank fraction, per-position empty rate, per-pair nasal counts
per split).

- **F-A `peakwin` (primary candidate).** lv60 hidden layers {8, 12, 18}
  (18 included for the Large-60k phonetic-peak literature, §5; 8/12 retained
  for continuity). For phone `j`: peak frame `t* = argmax_t p(phone j | t)`
  restricted to the Viterbi neighbourhood (frames between the midpoints to
  neighbouring phones' peaks, blank runs included); feature = mean hidden
  over `[t*−2, t*+2]` (5 frames, 100 ms). Blank-excluded by construction
  (window forced around the phone peak, blanks inside the window are vowel
  acoustics, not silence). Variants ±1/±3 recorded as diagnostics only, not
  selectable (avoids window-size fishing).
- **F-B `fbweight`.** Same layers. Posterior-weighted pooling with CTC
  forward-backward occupancy `γ_t(j)` from STIT's existing
  `forward_backward` (MEASURED present in `ctc_tail.py`, with edit-score
  machinery and tests against direct forwards): feature =
  `Σ_t γ_t(j)·h_t / Σ_t γ_t(j)` over the vowel's support. This is the
  principled blank handling: blank-dominated frames get weight only insofar
  as the full forward-backward assigns them to phone `j`.
- **F-C `dsp`.** Direct acoustic nasalisation features over F-A peak windows
  (spans from F-A; no lv60 hidden states): per-vowel-segment means of
  (i) `A1−P0` in dB (A1 = harmonic amplitude at F1; P0 = amplitude of the
  low nasal peak ~250 Hz; smaller = more nasal), (ii) F1 bandwidth in Hz
  (wider = more nasal), (iii) spectral tilt / band-energy slope,
  (iv) low-band (0–500 Hz) energy share and nasal-murmur band (250–450 Hz)
  energy ratio, (v) vowel duration from the F-A window extent. STIT reuse:
  `stit.dsp_features.formant_tracks` already provides LPC F1..Fn + bandwidths
  (MEASURED present); framing/power-spectrum helpers exist there too. No
  existing A1−P0/nasalance measure was found in STIT (MEASURED by search:
  no `A1-P0`/nasalance code; only phoneme-inventory mentions of nasality) —
  A1−P0 extraction is new code (UPB-side first; candidate STIT addition
  later, owner decides). Classifier: LDA on standardised DSP vector (same
  gates). Literature effect sizes (oral→nasal): A1−P0 ≈ −4.2 dB (English
  coarticulatory) and −5.7 dB (French phonemic), F1 bandwidth and spectral
  tilt the other two large-effect correlates (Styler et al. 2017; Chen
  1995/1997 line — §5). PT values must be calibrated on PT real speech;
  do not import thresholds.
- **F-D `ipa-swap` (second wave, only if F-A…F-C fail calibration).** Replace
  the span recogniser with an IPA-phone CTC model whose inventory emits PT
  nasal vowels (XLSR-53 eSpeak-IPA fine-tunes publish ~392 IPA tokens;
  §5). Eligibility gate *before* any probe fit: STIT `phonetics.calibrate`
  `nasal_vowel` cell USABLE on real PT speech (recall ≥0.70, Youden J ≥0.50,
  marked ≥30; thresholds MEASURED from `phonetics.calibrate` defaults).
  Spans/peaks from that recogniser + F-A pooling on lv60 hidden (recogniser
  and feature extractor may differ; record both identities). This wave also
  resolves rank-3 coverage for §69 primary scoring, where host-seq alignment
  (oral host) already maps fine but real-speech nasal training segments need
  nasal tokens.

Selection rule (unchanged from §69c): a front-end locks iff held-out AUC
≥0.80 overall AND ≥0.70 per vowel pair (n≥30 held). Among locked candidates:
lowest layer first, `mean`-style pooling preferred at equal layer (retained
from §69c). If none locks: leg stays INCONCLUSIVE-measurer; human A/B (§4)
is the measurer of record. Front-end health aborts (pre-registered): if
after the encoding fix the per-position empty rate for `j < L/2` still
exceeds 5%, or median peak-window posterior mass is degenerate (single frame
carrying >95% of γ on >50% of segments), pooling assumptions are broken —
stop and diagnose rather than fit LDA (diagnostic abort, not a gate change).

### 3.2 Calibration protocol (real speech first; generated scoring once locked)

1. **Real PT pool.** Same pool/source as §69c (identical split seed) plus,
   only if nasal counts require it, additional real PT utterances from the
   same pool *selected blind to generated cells* under a pre-registered
   enrichment rule (e.g. "add utterances until each audited pair has ≥30
   held nasal+oral segments or the pool is exhausted; report achieved
   counts"). Enrichment adds data; it must not relax gates. Rationale:
   current held nasals ≈16 total (§2.1) make per-pair gates vacuous —
   a power defect, fixable with real data, not with lower thresholds.
2. **Per-pair reporting** for every base vowel with both classes (extending
   §69c's n≥30 rule: report n for *all* pairs, gate only where n≥30, and
   mark under-powered pairs explicitly — no silent omission).
3. **Anchor calibration** (identical to §69c): `G_ac = median[M(clean_mod) −
   M(clean_host)] > 0`, sign consistency ≥75% (≥6 scored pairs), synthetic
   anchor medians inside held-out real distribution (1.5×IQR extension).
4. **Anti-artifact controls** (identical targets): muffled clean_host
   (4 kHz brick-wall, as in `acoustic_probe69c.py`) median shift < 0.15·G_ac;
   random-vector steering cell < 0.15·G_ac (GPU generation; if not run,
   SUPPORTED degrades to descriptive — existing `decide69c` behaviour,
   retained); non-target oral-vowel |ΔM| median < 0.15·G_ac; dual alignment
   (host-seq primary, mod-seq reported).
5. **Decision** via existing `decide69c` unchanged: SUPPORTED-acoustic iff
   calibration + median ΔM(C1−C9) ≥ 0.25·G_ac with CI95>0 + sign ≥75% +
   ΔM(C1−C3)>0 CI95>0 + controls pass. NEGATIVE-acoustic iff CI95 upper
   < 0.20·G_ac. Otherwise INCONCLUSIVE. (`acoustic_leg.decide69c`,
   MEASURED; §69b's CI-contains-0-as-negative defect stays corrected.)
6. **§70 carry-over:** per the §70 amendment, cross-language use requires
   real 3rd-language (FR/PL) nasal-speech AUC ≥0.80 plus B-oral false-alarm
   calibration *before* scoring B generations. §69d front-end lock does not
   transfer across languages without that check (MEASURED requirement from
   `docs/SUPERVISED_TRACK.md` §70 amendment).

### 3.3 Estimated CPU cost (parametric; timings NOT-verified)

No wall-times are stored for the §69c sweep (MEASURED absence), and lv60
weights are not on this Mac, so absolute seconds cannot be computed here.
Cost model per front-end wave over `N` pool utterances:

- F-A: one lv60 forward per utterance (all layers read from the same pass,
  §69c already does this) + peak search. ≈ §69c cost ×1. Dominant term:
  `N × forward_time`. Time it on the worker with a 20-utterance probe in D0
  and extrapolate linearly before launching the full sweep (HYPOTHESIS:
  transformer forward is >90% of cost; window pooling is negligible numpy).
- F-B: F-A cost + one `forward_backward` per utterance for the *host/general*
  alignment (O(T·L) log-space numpy in STIT; T≈250 frames for 5 s, L≈30 →
  ~10⁴–10⁵ elementary ops/utterance). INFERENCE: +10–25% over F-A; verify in D0 timing probe.
- F-C: reuses F-A spans/peaks (no extra NN forward if run in the same pass);
  cost = LPC formant tracks + spectra over vowel windows only. Cheapest
  marginal cost; F1 tracking failures (NaN roots, STIT flags reliability)
  must be counted and reported, not dropped silently.
- Human A/B (§4): zero GPU/CPU beyond file inventory + level logging.

Budget note: all §69d waves are CPU (`cpu.sh` on workers per house rules);
the only GPU item remains the optional random-vector generation cell.
Do not launch full-pool runs until the D0 timing probe fixes `forward_time`.

### 3.4 Minimal discriminating experiment (real-speech only, stop rules)

- **D0 — deployment identity + bug liveness (minutes, worker CPU).**
  (a) `sha256sum` deployed `stit/ctc_tail.py` on each worker vs the
  `8b9631f` blob; same for the four consumer scripts vs this checkout.
  (b) Synthetic sustained-posterior probe (appendix code) through the
  *deployed* `segment_features`: `[]` for `j≥2` (L=5) confirms the live bug.
  (c) Dump deployed lv60 `vocab.json` nasal coverage (which PT nasal glyphs
  exist). (d) 20-utterance timing probe. **Stop/branch:** if (b) refutes the
  bug on workers, halt this recovery path and diff worker vs repo code —
  §2 ranks 2–6 still apply, rank 1 moves to "not present".
- **D1 — bug-fix-only sweep (the discrimination run).** Identical §69c
  config (layers {6,8,10,12,16,20}, mean pooling, same split) with only
  `s == j` fixed (+ `_path_score` indexing fix). Record: full `span_len`
  distribution, blank fraction, per-position empty rate, per-(pair×split)
  nasal/oral counts, AUCs. **Readout:** AUC ≥0.80 overall (+per-pair rule)
  → encoding bug was sufficient; proceed to §3.2 anchor calibration with the
  locked (§69c-rule) front-end. AUC in 0.60–0.80 with median span 1–2 →
  peakiness is the next bottleneck → D2. AUC ≈0.55 *with* healthy spans
  (median ≥4) → features/labels problem → D2 F-C/F-D prioritised.
- **D2 — pooling/DSP bake-off (only if D1 does not lock).** F-A vs F-B vs
  F-C on the identical split (§3.1). Same gates. If F-C alone locks, the
  measurer of record is DSP (recogniser-independent — acceptable: §69d
  promises a calibrated measurer, not a neural one).
- **Generated scoring** (anchors → controls → C9/C2/C1/C3 via `decide69c`)
  only after a lock. Part A re-run (fixed last-phone test `s == L−1`) is a
  separate CPU job on existing dumps; run it regardless of D1/D2 outcome
  because the §71b trigger record is currently invalid (§2.5) — but label
  its output as a correction, not a new hypothesis test.

## 4. Blind human A/B listening protocol for the 15 PT pairs

Candidate measurer of record if §69d fails to lock (per §69c preregistration).
This is a *separate* preregistration (receipt §69c: "separate
preregistration; execution needs human labelling"); the sketch below is
written to be lifted into it without changing decision numbers.

### 4.1 Material (existing DGX wavs only; no new generation)

Per pair (15 pairs; keys MEASURED from `acoustic_probe_out.json` records):
`clean_host`, `clean_mod` (Gate-0B anchors, cfg9101; sides `base` /
`replace_nasal`) and steered `C9`, `C2`, `C1`, `C3` (cfg9201, side `base`) —
6 wavs/pair, 90 total. Locate with the existing glob
`*{pair}__{side}__*.wav` (`find_wav`, `acoustic_leg.py:32-34`, MEASURED);
verify completeness by count (expect 90; any missing wav excludes its pair
from human scoring with the reason recorded — coverage rule §4.3 applies to
*scored* pairs). Steps before listening: SHA-256 manifest of all 90 files;
`stit.audio` level/clip report per file (flag clipping/near-silence; exclude
only by pre-registered integrity rule, report exclusions); **no loudness
normalisation that hides defects** (house listening-pack rule): present
files as generated, log levels; a level-matched second pass is allowed only
as a sensitivity analysis, never as the primary. Full utterances presented
(nasality is perceived in context; gating to the vowel would change the
task). Corpus recordings are never used as prompts here (not applicable —
all material is generated/anchor wavs already on the workers).

### 4.2 Blinding, randomisation, task

- Files renamed to hash IDs; the key (hash → pair × source) is held by the
  analyst and not shown to raters. Within each trial, left/right (A/B)
  order randomised per rater with recorded seeds; trial order randomised
  per rater; no rater hears the same pair's anchor and steered blocks in a
  revealing order (blocks separated, anchor block first for calibration
  integrity but labels blind).
- **Primary task** (per trial): "In which recording does the target vowel
  sound more nasal?" (forced choice A/B + 3-point confidence). Target vowel
  identified to the rater by orthographic word + position marker in the
  transcript shown *without* IPA nasal marks (showing `ã` vs `a` would
  unblind the expected direction).
- **Trial types:** (i) anchor calibration: `clean_mod` vs `clean_host`
  (15/pair-set); (ii) primary: `C1` vs `C9`; (iii) specificity: `C1` vs
  `C3`; (iv) artifact control: muffled `clean_host` (4 kHz LP, generated
  on the fly by the existing `lowpass4k`) vs `clean_host` (expect ≈chance);
  (v) catch: identical file vs itself under two hash IDs (expect ≈chance /
  "no difference" behaviour). Types (iv)–(v) are controls, not gates on
  raters — they gate the *measurer* (§4.3).
- **Raters:** PT-proficient listeners (native preferred). Minimum viable:
  **5 raters**, target **8–10** (power discussion §4.4). Screening rule
  pre-registered on anchors only: a rater whose anchor-block accuracy
  (clean_mod chosen over clean_host) is at chance (≤8/15) is excluded from
  primary scoring (reported, not silently dropped). The owner may rate as
  one rater with the conflict declared (owner labelling is the pending item
  in the receipt); owner-as-sole-rater is **not** acceptable (no
  independence, no agreement estimate). Headphones + quiet room attested;
  session ≤30 min with breaks (45–60 trials/rater ≈ 20–30 min at
  ~25 s/trial including replay limit of 2).

### 4.3 Scoring mapped onto the `decide69c` gates (same numbers, human units)

Unit of analysis = **pair** (n=15). Raters are replicates within pair;
rater-level pooling across pairs (pseudoreplication) is forbidden for gates.

Per contrast `X−Y` and pair `p`: `s_p = (n_X − n_Y)/n_raters ∈ [−1, 1]`
(preference margin; a "more nasal" choice for `X` scores +1). Bootstrap CI
over pairs (resample 15 pairs, 4000 replicates, as in `decide69c`).

- **Calibration (anchors rated blind):** `G_hum = median_p s_p(clean_mod −
  clean_host)`. Require `G_hum > 0`, sign consistency ≥75% of pairs
  (≥12/15 with `s_p > 0`), **and** catch-trial false-preference consistent
  with chance (exact binomial, two-sided p>0.05 on pooled catch trials —
  reported, gate is the pre-registered bound, not post-hoc). If calibration
  fails → INCONCLUSIVE-measurer (human), same as §69c semantics. Note: this
  replaces the automated IQR-overlap gate, which has no human analogue;
  anchor *discriminability by blind listeners* is the human calibration.
- **SUPPORTED-acoustic (human)** iff calibration passes AND
  `median_p s_p(C1−C9) ≥ 0.25·G_hum` with CI95>0 AND sign ≥75% (≥12/15,
  `s_p>0`) AND `median s_p(C1−C3) > 0` with CI95>0 AND muffled-control
  `median s_p(muffled−host) < 0.15·G_hum` (one-sided as written; muffled
  should not sound *more* nasal). Random-vector control: human analogue
  would need generated `C_rand` wavs (GPU cell); if not run, verdict caps
  at descriptive (identical degradation rule as `decide69c`).
- **NEGATIVE-acoustic (human)** iff calibration passes AND CI95 upper bound
  `< 0.20·G_hum` (equivalence bound; CI containing 0 alone is INCONCLUSIVE
  — the corrected §69c semantics, retained).
- **Coverage:** scored pairs <50% of 15 (i.e. ≤7) → INCONCLUSIVE-coverage.
  `C2` dose ordering reported descriptively (no gate), plus `C1−C2`,
  `C2−C9` margins for the record.
- Report per-pair margins, per-rater anchor accuracy, Fleiss' κ / pairwise
  agreement, and the full trial-level table (hash IDs + key) as the receipt.

### 4.4 Minimum counts and limits (honest power statement)

- Pairs are fixed at 15 (existing panel; generating more pairs is a new
  experiment, out of scope). With n=15, the ≥75% sign gate needs ≥12/15;
  under the null (p=0.5) P(≥12/15)≈0.018 — the gate is strict. Median-margin
  CI95 over 15 pairs is wide: only large effects (median margin ≳0.4–0.5 in
  preference units, rater-consistent) will clear SUPPORTED. Expect
  INCONCLUSIVE unless steering is perceptually strong. This is a property
  of the panel size, not a defect to be repaired by lowering gates.
- Raters: 5 is the floor for a median margin with any stability; 8–10
  recommended. More raters sharpen `s_p` (granularity 1/n_raters) but do not
  narrow the pair-level CI much beyond ~10 raters (pair heterogeneity
  dominates) — INFERENCE from the variance decomposition; state it in the
  preregistration rather than promising precision.
- **Limits:** (1) Perception integrates duration, voice quality and context,
  not only nasalisation — a `C1` win could ride vowel lengthening (nasal
  vowels *are* longer, §1.6) or prosody; the muffled control and anchor
  calibration bound but do not eliminate this confound. The claim supported
  is "sounds more nasal to blind PT listeners", not "velum lowered by X".
  (2) Single voice/prompt family per pair (anchors and cells share the
  Gate-0B/9201 setup) — no speaker generalisation. (3) Raters cannot be
  blind to the *existence* of a nasal/oral contrast (task wording reveals
  the dimension); they are blind to condition assignment. (4) Human
  calibration (anchor discriminability) conflates rater sensitivity with
  anchor quality — if anchors themselves are weak, `G_hum` shrinks and all
  relative gates shrink with it (same circularity guard as §70: anchors are
  *generated*, so human calibration validates the measurer against the
  generator's own clean endpoints; acceptable here because anchors are the
  unsteered endpoints of the same system, but state it).

## 5. Cross-language / front-end options from the literature

All web findings below are from search results consulted for this note
(no model/data downloads). URLs as returned by search.

**Frame-rate landscape (why 20 ms is not the bottleneck).**
Wav2vec2-family encoders (base/large, XLSR-53, XLS-R, MMS) all emit frames
every 20 ms via 320× (16 kHz) convolutional downsampling — e.g. "One frame
every 20 ms" for XLSR-53/MMS CTC models, stride 320 @16 kHz for
wav2vec2-base. No mainstream SSL backbone offers a finer phonetic grid;
switching SSL families (HuBERT, WavLM — also 20 ms) changes representations,
not resolution. Truly finer grids exist only outside SSL: MFA/Kaldi GMM-HMM
aligners run 10 ms frames with ≤25 ms boundary precision (TIMIT 72% of phone
boundaries within 25 ms) at the cost of a per-language dictionary/acoustic
model and a Kaldi environment on both workers (symmetric-deployment burden).
Phones run ~10–15/s; a 50 fps posteriorgram oversamples 3–5×. The binding
constraint is CTC *peakiness* (labelled frames 14–21% of timeline; spikes of
1–2 frames — torchaudio tutorial warning), not fps. Fixes at fixed fps, in
§69d order: peak-window pooling (F-A), forward-backward occupancy weighting
(F-B; STIT already implements `forward_backward` with junction-sum edit
scores verified against direct forwards), duration-constrained/segmental
decoding (HYPOTHESIS-level alternative if F-A/F-B fail; more new code than
F-B), and blank forward-fill rules as used by some CTC aligners (equivalent
to a window choice — must be pre-registered, not tuned).

**Which layers carry phonetics (lv60 = large, 24 layers).**
Layer-wise probing of wav2vec2-Large-60k finds phonetic information most
salient around layers 11 and 18/19 with a dip between (vs base-model peak
~6–7) — hence F-A layers {8,12,18} straddling the reported peaks. SUPERB
phone-recognition results correlate with mid-layer phonetic clustering.
INFERENCE: §69c's flat 0.52–0.58 across L6…L20 says nothing about layers
(it measured wrong-phone features, §2.1); D1 retests the full set cheaply
since one forward yields all layers.

**Phonetic posteriorgrams / IPA recognisers (the vocab fix).**
XLSR-53 fine-tuned for eSpeak-IPA phone recognition emits 392 IPA tokens
(incl. nasal vowels in the eSpeak inventory) at the same 20 ms grid —
exactly the inventory property lv60 lacks for PT (§1.5). Forced alignment
with such models via torchaudio `forced_align` + `merge_tokens` is the
standard recipe; note `merge_tokens` spans are again labelled-runs
(peaky), so the pooling fix (F-A/F-B) must be applied downstream regardless
of recogniser. Eligibility for any recogniser in UPB measurer roles should
be STIT's own calibration contract (`phonetics.calibrate`: per
(language, feature) USABLE iff recall ≥0.70 and J ≥0.50 on ≥30 real marked
tokens, else UNRELIABLE/NOT_MEASURED) — MEASURED present in STIT.
The rejected grapheme snapshot fails this by construction (no nasal-vowel
tokens to recall).

**Direct acoustic nasality measures (recogniser-free arm).**
`A1−P0` (Chen 1995/1997): A1 = amplitude of the harmonic peak at F1, P0 =
amplitude of the lowest nasal peak (~250 Hz, nasal formant); A1 falls and P0
rises with nasality, so smaller A1−P0 = more nasal. Styler et al. (2017,
English + French) found three large oral→nasal effects: A1−P0 (−4.16 dB
English coarticulatory, −5.73 dB French phonemic in pooled regressions),
F1 bandwidth (widens with nasal coupling losses), and spectral tilt. A
700–1800 Hz spectral zero and F1-bandwidth widening are further reported
correlates. Boundary conditions (HYPOTHESIS to verify in F-C calibration):
A1−P0 needs a reliable F1 estimate (harder for high vowels with low F1 near
P0); LPC formant tracking failure rates must be reported per vowel class;
PT-specific magnitudes (diphthongal nasal vowels with murmur phases, §1.6)
may differ from FR/EN values — hence calibration on real PT with the §69c
gates, no imported thresholds. STIT `dsp_features.formant_tracks` (LPC
roots → F1..Fn + bandwidths with reliability flags) covers (ii) today;
(i)/(iii)/(iv) need new numpy code over existing framing helpers.

**Cross-language transfer discipline.** §70 amendment (MEASURED): a measurer
locked on PT does not score language B until calibrated on real B-adjacent
nasal speech (FR/PL AUC ≥0.80) with B-oral false-alarm rates measured.
Literature supports the caution: A1−P0 effects differ phonemic vs
coarticulatory (FR −5.7 dB vs EN −4.2 dB), and SSL phonetic layers are
language-mixture dependent (XLSR/MMS multilingual vs lv60 English-centric —
lv60's PT behaviour is itself part of what D1 measures). Units-per-second
note: at 50 fps posteriorgrams, per-phone evidence pooling over ±2 frames
(100 ms) matches vowel-nucleus scale in all languages considered; boundary-
precision-critical uses (stop bursts, VOT) would want MFA/10 ms, vowel-
quality uses do not.

### References (web search, this session)

- Torchaudio CTC forced-alignment tutorial (peaky warning; `forced_align` /
  `merge_tokens` API): docs.pytorch.org/audio (forced alignment pages).
- CTC aligner labelled-coverage report ("CTC is peaky: labelled frames cover
  only 14–21 % of the timeline"): Hugging Face model card `Vatho/koelsch-wav2vec2-ipa`.
- Wav2vec2 frame grid (320×, 20 ms): multiple HF CTC model cards (XLSR-53
  eSpeak IPA 392 tokens; lv60 phone models; MMS aligners at 50 fps).
- Layer-wise wav2vec2 probing (Large-60k phonetic peaks ~L11, L18/19):
  arXiv:2107.04734 ("Layer-wise Analysis of a Self-Supervised Speech
  Representation Model").
- Nasality acoustics: Styler et al. 2017, JASA 142:2469 (A1−P0, F1 bandwidth,
  spectral tilt; FR/EN regressions); Chen 1995/1997 (A1−P0 definition, via
  ICPhS2015/JASA survey reports); Zellou et al. 2024 (A1−P0 usage).
- PT nasal-vowel duration: European Portuguese `V < VG = VN` (HAL halshs-02407151);
  São Tomé tautosyllabic nasalisation +48% duration; BP airflow/duration
  studies (Journal of Portuguese Linguistics 2021). Full texts not fetched;
  values used only at the order-of-magnitude level in §1.6.
- MFA precision (10 ms frames, ≤25 ms boundaries, TIMIT figures): MFA
  reviews/overviews via web search (EmergentMind topic page; speechdata.ai
  aligner comparison).

## 6. NOT-verified items (explicit)

1. **Worker deployment identity:** SHA-256 of deployed `ctc_tail.py` and the
   four consumer scripts on each DGX vs pin `8b9631f` / this checkout. The
   entire rank-1 diagnosis assumes identity (D0 decides). Also untested:
   whether `STIT_SRC` at run time pointed at `~/upb-runtime/stit/current`
   for the §69/69b/69c/Part-A runs (queue manifests not read here).
2. **lv60 vocabulary nasal coverage:** which PT nasal glyphs (`ã ẽ ĩ õ ũ ɐ̃
   ɔ̃` + combining forms) exist as tokens; per-glyph abstention counts.
3. **Span/blank statistics on real PT:** full `span_len` distribution,
   blank fraction, posterior peakiness (γ entropy), per-position empty
   rates — all need DGX audio + weights (D1 outputs).
4. **Per-split nasal counts** (train/held × pair) in the sweep pool; pool
   utterance count and §69c wall-time (cost model in §3.3 is parametric).
5. **DGX wav inventory** for §4: existence/completeness of all 90 files
   (15×6) under the `find_wav` globs; anchor/cell directory paths.
6. **PT vowel durations in this pool** (§1.6 frame counts are literature-
   scaled INFERENCE).
7. **§68 code path** (`probe_frozen`): not read for this note; "untouched"
   (§2.5) means no shared span code was found in the files read, not a
   verified independence proof.
8. **Unrun proposals:** F-A/F-B/F-C/F-D AUCs and costs; F-B overhead estimate;
   Whisper-encoder frame-rate remark in early drafting was dropped as
   unverified (not relied on anywhere above); human-protocol power figures
   beyond the binomial arithmetic (§4.4) are INFERENCE.
9. **STIT pinned-tree parity:** local `mynah-stit` HEAD vs worker pin
   `8b9631f` for modules other than `ctc_tail.py` (only `ctc_tail.py`,
   `phonetics.py`, `dsp_features.py` headers were read; `dsp_features`
   formant API read at header level only).

## Appendix: synthetic probes run for this note (local CPU, no downloads)

Probe 1 (encoding mismatch, §1.3): sustained posteriors (12 frames/phone,
L=5, T=60) through local `stit.ctc_tail.viterbi_states` → path
`[0]*12+[1]*12+[2]*12+[3]*12+[4]*12`; consumer test `s==2j+1` → phone 1's
frames for j=0, phone 3's for j=1, `[]` for j=2,3,4. Reproducible snippet:
build logp with `log(0.65)` on the true phone, `log(0.25)` on blank,
`log(0.10/(V−2))` elsewhere; call `viterbi_states(lp, targets, 0)`.

Probe 2 (peakiness, §1.3): peaky posteriors (blank 0.85, one 0.92 peak per
10-frame block, L=10, T=100) → Viterbi spans 1 frame/phone, 90 blank frames;
sustained control → 10 frames/phone, 0 blanks. Same entry point.

Recompute (§2.1): pure `json`/`statistics` over `sweep69c_out.json`,
`acoustic_probe_out.json`, `decomp_*.json` — empty rate 1816/3621 = 50.2%;
mean vs centre3 AUC differences 0.0 at L∈{6,8,10,12,16,20}; scored-pair
G/C1−C9 signs as tabulated. No audio, weights, or network were used.



