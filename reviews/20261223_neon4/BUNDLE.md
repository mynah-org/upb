# Neon High consultation #4 — STIT↔UPB contract audit: findings, blast radius, fix sufficiency

Independent review. Read-only; classify MEASURED (inlined/readable
source) / INFERENCE / HYPOTHESIS. Do not grant GO for pin changes,
training, or deployment.

Background: UPB S69-04 — sec.69-family measurers assumed extended-state
indices (2j+1) while STIT `viterbi_states` returns phone indices;
invalidated sec.69/69b/69c failure reasons and the Part A trigger
(verdicts stand as no-claims). A systematic contract audit followed
(inlined: CONTRACT_AUDIT.md, 625 lines: producer contracts at pin
8b9631f3f872982909d914f60b2b949442844ff, findings F-0..F-38 grouped
STIT bugs / UPB consumer bugs / underspecified seams / calibration,
positive controls, STIT test audit, NOT-verified list).

Already fixed by coordinator after audit (verify sufficiency):
- F-4 (paired_recognition global UNCALIBRATED leak): per-readout set
  via items_of.last_uncalibrated + pair(uncalibrated=...) parameter;
  regression tests test_paired_recognition_leak.py (pass).
- S69-04 five files: s==j convention + _path_score phone-index fix +
  regression test.
- STIT branch fix/phone-spans-contract: canonical phone_spans helper
  + contract test (64 passed with PYTHONPATH=src). NOT merged, UPB pin
  unchanged. Note: that branch base (research/phonetic-backends HEAD)
  diverges from the UPB pin lineage (merge-base 986d853).

Q1 (audit completeness). Which contract classes in the audit remain
unexamined or underweighted (frame-rate conversions between 12.5fps
Mimi / 50fps CTC / STIT bounds clocks; sample/second rounding in
trim tools; EOS terminal-slot semantics in upbn probes; speaker/seed
aggregation denominators in campaign scorers)? Name the single most
dangerous unexamined seam and a cheap probe for it.

Q2 (finding triage). For F-2 (eos_label_dump per-item mapping/logp
switch), F-5 (abstentions as CER 1.0), F-6 (frozen valid-language set),
F-13..F-17 (STIT producer bugs): confirm or refute severity
(DISTORTS vs INVALIDATES) and retrospective scope. Which past UPB
conclusions that cite D1 EOS label sets, paired recognitions, or
independent-content CERs must be corrected vs merely caveated?
What rescoring is possible from stored artifacts without regeneration,
and what is unrecoverable?

Q3 (fix strategy). Canonical phone_spans(path, owner) in STIT (the
audit recommends owner-parameterised spans for the prefix/suffix
owner semantics) vs UPB-local fixes: is adding producer-side helpers
the right hardening, or does it proliferate conventions? Assess the
branch-divergence problem: how should the pin bump be executed
(cherry-pick onto pin lineage + metric-compat diff vs rebase), and
what compatibility evidence would you require (metric deltas on
stored artifacts, byte-identical outputs on pinned fixtures)?

Q4 (Part A / sec.69 rerun sufficiency). The audit's F-3 lists Part A
defects beyond the encoding bug (viterbi-None crash, zero-frame last
phone as omission, +1 offset fork vs eos_replay.classify). Given F-3,
is the planned D0/D1/D2 rerun sequence sufficient to rehabilitate the
acoustic leg and Part A trigger, or must the completeness classifier
be redesigned (posterior-margin criterion calibrated on TRUNC_ONLY
controls) before any rerun is interpretable? State the minimal
calibration battery.

Q5 (process). These bugs share a shape: formally valid output,
semantically wrong. What producer-consumer contract testing regime
would you mandate for STIT↔UPB (synthetic fixtures with known ground
truth per module, convention types, fail-closed validators, mutation
tests)? Which ONE regime element gives the highest bug-detection per
effort, and what should explicitly NOT be built?

End with: confirmed/refuted per major finding, the corrected blast
radius for S69-04-family results, and your verdict on whether the
pin-bump + rerun plan is sufficient or must be extended.


===== FILE: reviews/20261223_mac_research/CONTRACT_AUDIT.md =====
# STIT ↔ UPB contract audit (Mac, 2026-12-23)

Scope: every STIT module UPB actually consumes, producer contract (at the pin) vs
consumer interpretation, hunting for analogues of the S69-04 state-encoding bug.
Audit bounds (per task): `upbn/`, `experiments/`, `tests/`,
`reviews/20261223_a2acoustic/` (plus spot checks noted). STIT was read, not modified.
All probes are synthetic-array Python runs on this Mac; nothing DGX was touched.

## Pin verification (read this first)

- The task brief's hash `…9494742844ff` does not exist in the STIT repo. The real pin
  (docs/PINS.md, STATE.md, `tools/release/build_g1_public_listening_pack.py:28`) is
  `8b9631f3df872982909d914f60b2b949442844ff`. All citations below are to that tree,
  extracted read-only to `/tmp/stit_pin_audit` (`git archive <pin> src tests`) and
  cited as `stit/<module>.py:<line>` in the pin tree.
- The local checkout `~/source/personal/mynah-stit` is at `7f9641f`, a **divergent
  branch** (merge-base `986d853`): it lacks pin-only `select.py`, `receipt.py`,
  `identity.py` and paired-v3, and adds `continuation.py`, `audiomeasures.py`,
  `independence.py`, and a changed `phonetics.py` (HEAD adds a `prefix` option and
  new features; default behaviour preserved). Blob identity pin-vs-HEAD: **identical**
  for `ctc_tail, speech_bounds, acoustic, dsp_features, recognition, asrtext,
  alignment, phonemes, segmentation, eos_margin, audio, prompt_quality`;
  different for `phonetics.py` and `paired.py` (see F-20). Working tree clean.
- This Mac has **no deployed pin** (`~/upb-runtime/stit/` absent), so fail-closed
  importers (`boundary_gaps`, `fr_nasal_export`, `gem_interval`) correctly refuse
  here unless `--stit-src` is given. Tools hardcoding `~/stit-integration/src`
  (also absent) fail with ImportError. Probes below ran against the extracted pin.

## Producer contracts at the pin (exact conventions)

### `stit.ctc_tail`
- `prefix_forward(logp[T,V], targets, blank) -> {prefix[L+1], full, T, L}`:
  `prefix[k]` = log P(audio holds exactly `targets[:k]`), **sum over paths**;
  `full == prefix[L]`. Raises `ValueError` if any target equals `blank`.
  Extended sequence is internal only: `blank l1 blank l2 … lL blank` (S=2L+1).
- `min_frames(targets) = L + #(adjacent equal pairs)` — repeated labels need a
  blank frame between them.
- `viterbi_states(logp, targets, blank, k=None)`: per-frame **index into the
  `targets` list** (0..L-1), `-1` = blank frame. It is a *token* index, not a phone
  index and not a token id, whenever `targets` came from `map_phones` with
  split/merged phones. `k` truncates targets to `targets[:k]`. Returns `None` iff
  `T==0`, `T < min_frames(targets[:k])`, or the best path is `-inf`. **No blank-in-
  targets check** (probe: targets containing blank silently yield spans whose
  `ids[s]` is the blank id); out-of-vocab ids raise raw `IndexError`.
- `verify(logp, targets_token_ids, blank, cfg, n_phones)`: missing counts are in
  **tokens**; `margin_per_phone` divides by `n_phones or L`. Verdict `MISSING` iff
  `P(>= min_missing=2 tokens missing) >= p_flag=0.5` — one missing token can never
  be `MISSING` by default. Abstain paths return **different key sets** (probe:
  empty/short → `{status,reason,verdict,L,T}`; `verify_ipa` unmapped →
  `{status,verdict,L,reason,mapping,unmapped}` with `L=len(phones)` in *phones*,
  no `T`; measured and fit/rate abstentions → full 17-key dict with `L` in tokens).
- `expected_phones(ipa)`: per-whitespace-word `phonetics.segment`, flattened.
  Per-word calling is load-bearing: identical phones across a word boundary stay
  two phones (`la a` → `[l,a,a]`); within a word `tt` merges to `tː`.
- `map_phones(phones, inventory{token:id}, cfg) -> {ids, owner, rules, unmapped,
  collapsed, dropped}`: `owner[i]` = phone index token `i` came from; dropped
  (declared `equiv: []`) and unmapped phones emit **no token and no owner entry**,
  so owner indices after a drop are shifted, not identity. Rules tried in
  `cfg["rules"]` order (default `exact, equiv, unlength, split`; `strip_marks`
  off): `unlength` emits a long phone **once**; `split` is greedy longest-match
  **without backtracking**; an `equiv` entry whose tokens are missing falls
  through to the next rule silently; phones and inventory keys are compared in
  NFC (colliding inventory keys silently overwrite — F-13). `collapsed` lists
  every non-exact mapping `[phone, tokens, rule]`; the verifier can check its
  position, never its contrast.
- `forward_backward/deletion_scores/wildcard_scores/edit_scan`: exact CTC
  likelihoods of edited sequences (brute-force-pinned in STIT tests). **No UPB
  consumer in scope uses them** (grep: zero call sites).

### Segmentation — three different producers in one STIT pin
1. `ctc_tail.expected_phones` = per-word `phonetics.segment` (`segment:73-100`):
   NFC + `canon` (g→ɡ, `:`→ː, ʦ/ʧ/ʤ→tied spellings, then untie per token);
   stress dropped, tone dropped (default), `tt`→`tː` merged — **including across
   word boundaries if called on a whole string**.
2. `phonetics.segment(whole_string)`: same, but the geminate merge crosses words
   (`la a` → `[l, aː]`, probe-confirmed).
3. `segmentation.segments` (`stit.ipa-seg/1`, `prefix=True, all_modifiers=True`):
   prenasal/click prefixes stay with their base, tone/stress are separate SUPRA
   items (dropped only via declared equivalences), **no geminate merge**
   (`patta` → `[p,a,t,t,a]`), no g/colon canon unless `ascii_g` equivalence.
Used by `recognition` (with `RECOGNISER_EQ`); silence about which segmentation a
count refers to is the single largest latent mismatch class (F-16, F-30).

### `stit.speech_bounds` (frame_s = 0.02 s = 50 fps)
- Non-overlapping frames `[i·fs, (i+1)·fs)`; `frame_levels` **truncates** a
  partial last frame. `speech_start_s_est = first_run_start·fs`,
  `speech_end_s_est = min(last_run_end_exclusive·fs, total)` (end-exclusive),
  `effective = end − start` (internal pauses included), everything rounded to
  3 dp. `total_s = len/sr` (full length, remainder included).
- Not found ⇒ `speech_found=False`, `speech_start/end = None`, `effective=0`,
  `lead=trail=total_s`. Speech candidate: RMS `> max(p10+10dB, p99−45dB)`, runs
  ≥ 2 frames; not found iff `p99 < −90 dBFS` or `p99−p10 < 12 dB`.
- `measure_hybrid(x, sr, content_start_s, content_end_s)`: content passed in
  **seconds** (start of first / end of last non-blank recogniser frame), clamped
  to `[0,total]`; energy may extend content only through contiguous frames
  `> p10+6dB`. **No UPB consumer in scope** (grep: zero call sites).

### `stit.acoustic` / `stit.audio` / `stit.prompt_quality` / `stit.genaudio`
- All use 20 ms non-overlapping frames but **different remainder and silence
  semantics under the same field names** `lead_s_est/trail_s_est`:
  `speech_bounds` trail is against full `len/sr`; `acoustic`/`audio` trails are
  against `k·fs` with `k = len//frame` (partial last frame dropped; probe:
  1.807 s clip → SB trail 0.507, AC trail 0.500; silent clip AC lead=trail=1.000
  vs SB 1.007). `acoustic.silent` requires an active frame **and** loudest frame
  ≥ −60 dBFS (absolute −55 dBFS active floor inside), while `speech_bounds` is
  level-invariant — a −65 dBFS clip is `SB found, AC silent` (probe-confirmed).
- `audio.frame_db` is **relative to the loudest frame** (0 = peak), strict `>`;
  `audio.silence_profile` end = `(last+1)·frame`. `prompt_quality.measure`
  truncates to the first `window_s=5 s` itself; its Extractor path reads channel
  0 while `measure()` takes caller-supplied mono samples as-is.
- `genaudio.nphones(ipa)` counts NFD base characters minus a hand DROP set —
  **not** `expected_phones`: tie-bar affricate counts 2 (`at͡ʃa`→4 vs 3),
  half-length ˑ counts as a phone, `tt` counts 2 (probe). `sec_per_phone` =
  `active_s_est / nphones` (None when silent).

### `stit.dsp_features` + `stit.tokens` + `stit.features`
- Frame `i` covers `[i·hop, i·hop+win)` samples; `track_info.offset_s = win/2`
  is the **centre of frame 0**; missing values are NaN (bands above Nyquist,
  unrecovered formants), never zero. Formant tracks internally resample to
  `2·ceiling_hz`; their hop/offset are in that resampled clock's seconds.
- `energy_spans` returns `spans_s` as **[start, end) in seconds** but its
  `speech_mask` track_info uses offset `frame/2` (centre convention) — two
  conventions in one return dict.
- `tokens.frame_range(info, n, t0, t1)`: frames whose **centre** lies in
  `[t0, t1)` → half-open index pair, **never empty** (short span → nearest
  frame). `pool(..., "centre")` = middle element of the selected frames.
- No UPB consumer in scope uses `tokens.pool/frame_range`; `q_acoustic`
  hand-rolls an equivalent (F-24).

### `stit.recognition` / `stit.asrtext` / `stit.content`
- `recognition.hyp_segments(token_list)`: **one segment per recogniser token**
  (equivalences applied to the token as a whole, never re-segmented); a token
  emptied by an equivalence (e.g. a tone token under `ignore_tone`) drops out
  and `src[]` keeps segment→token mapping correct. `compare` op indices are
  *segment* indices; times/confidence are pulled through `src`.
- `window()`: best-window edit distance / target length; empty side ⇒
  `(1.0, False)`; ties take the earliest window end. `last_phone_missing`:
  substitution in last position counts as **reached**.
- `asrtext.wer_cer(ref, hyp)`: `content.norm` (NFKC, lower, Unicode P/S → space)
  both sides; WER denominator = ref words, CER = ref chars sans spaces; empty
  ref ⇒ `(None, None)`; empty hyp ⇒ `(1.0, 1.0)`.
- No UPB consumer in scope uses `recognition.observe/compare` (grep: zero);
  `asrtext.wer_cer` is used by `listening_gallery` and `independent_content`.

### `stit.eos_margin` (no UPB consumer) vs UPB `eos_replay`
- `FRAME_RATE = 12.5` **baked in as the default** for a module described as
  model-agnostic. `first_cross_rel = cross_index/rate − end` — first *crossing*
  step, frame-start instant. There is **no countdown parameter**: UPB's serving
  rule (`eos_replay.stop_frame`) stops `(countdown−1)` frames *after* the first
  crossing (probe: countdown 3 ⇒ stop 0.16 s later than `eos_margin`'s cross).
  Censoring (stopped = lower bound, capped = uncensored) is explicit and
  test-pinned; window is `lg[int(e) : int(e+win·rate)+1]`.

### `stit.paired.compare` (pin = v3, HEAD is older semantics)
- Per-unit mean differences; `mean_change`/`interval95`/`p_sign` are over
  **units**, not items. Binary no-change bound at the pin = rule of three over
  **units** (`3/len(vals)`); the local-HEAD copy uses `3/items_used` — a k-fold
  difference for k-seed units, silently different if PYTHONPATH points at HEAD.
- `attempted_population_upper` exists only at the pin and only when a value
  range is known (binary defaults `(0,1)`; numeric needs explicit `value_range`,
  and PER `edits/ref_len` is **not** bounded by 1). No UPB consumer reads it.
- `stit.select.units_of` = whole-utterance `phonetics.segment` + adjacent pairs
  **including cross-word pairs and the cross-word geminate merge**
  (`la a` → `[l, aː, l+aː]`, probe) — a different phone sequence than
  `expected_phones` for the same IPA.

### Clocks in play (the conversions consumers must not mix)
12.5 Hz Mimi/Pocket latents (80 ms; `eos_replay.FPS`, `eos_margin`, `content_frames
--rate`, `freerun FPS`) · 50 Hz wav2vec2 CTC + 50 Hz energy frames (20 ms,
`[i,i+1)·0.02` by convention in both, though a CTC frame is not an RMS span) ·
5 ms-hop DSP tracks (centres at `win/2 + i·hop`). UPB `train_repa.SUB=4` asserts
the 50/12.5 ratio ordinally from sample 0 (F-29).

## Findings

Severity: **INVALIDATES** = a stated result/verdict does not follow from its
measurement · **DISTORTS** = biased or non-comparable numbers, verdict logic intact ·
**COSMETIC** = hygiene/provenance, no numeric effect today. Classes are separated
as requested: STIT bugs / UPB consumer bugs / underspecified contracts /
calibration issues. `Producer` = pin `stit/…`, `Consumer` = UPB repo file.

### F-0 (baseline, already corrigendum'd) — S69-04 extended-state assumption
**INVALIDATES (past §69/§69b/§69c reasons; verdicts stand as no-claim).**
Producer `stit/ctc_tail.py:146` returns target indices; fixed consumers now use
`s == j` in token space with exact-only mapping (`acoustic_leg.py:57-91`,
regression `tests/test_acoustic_leg69.py:91-108` genuinely fails under the old
reading). Repo-wide grep finds **no remaining `2j+1` consumer** in scope; the
correct owners-based consumers (`boundary_gaps.words_from_viterbi:375-403`,
`fr_nasal_export.frames_from_path:229-235`, `q_acoustic.py:117-120`) were never
affected. Affected artifacts: §69/69b/69c receipts (reasons SUPERSEDED, §68
intact), §71b Part A trigger INVALID (STATE.md). Deployed DGX copies and the
worker-only `kab_probe_score.py` are **not verified** (see NOT-verified).

### A. STIT bugs (producer defect at the pin)

**F-13 [DISTORTS, latent] `map_phones` NFC inventory collision silently overwrites.**
Producer `stit/ctc_tail.py:182` rebuilds the inventory as
`{NFC(k): v}` — two tokens differing only by normalization (probe: `a+U+0303`
vs `ã`) collapse, last wins, no warning; `inv_rev` (:183) likewise overwrites
duplicate ids. No consumer can detect it from the return dict. Fix direction:
STIT-API-hardening (raise/record on collision; pin a test). Whether the lv60
vocab contains such a pair is NOT-verified (vocab lives on the DGX).

**F-14 [DISTORTS, latent] `viterbi_states` validation gap vs `prefix_forward`.**
Producer: `prefix_forward/forward_backward` raise on blank-in-targets (:75,
:365); `viterbi_states:115-146` does not (probe: blank target yields spans scored
as phone 0), and out-of-vocab ids raise bare `IndexError`. Every UPB consumer
derives blank as `vocab.get("<pad>", 0)` (`acoustic_leg.py:300`, probes sweep/
69/69c, `freerun_decomp71b.py:46`, `boundary_gaps.py:646`, `fr_nasal_export.py:336`,
`q_acoustic.py:71`, `completion_calib.py:73`, `eos_label_dump.py:248`): a
recogniser whose blank is not `<pad>`/0, or a vocab missing `<pad>`, silently
produces garbage spans in viterbi-only consumers (none of the probes call
`verify`). Fix: STIT raises `ValueError` in `viterbi_states` too + consumer-side
assert `blank in vocab` (consumer-fix, cheap).

**F-15 [COSMETIC] `verify`/`verify_ipa` ragged return keys.**
Producer `stit/ctc_tail.py:254-258,309-311` vs measured path :274-300 (probe
key sets in contract section). All in-scope consumers are safe (`boundary_gaps
.py:720-724` `.get` + try/except, `fr_nasal_export.py:418-422` filtered items,
`completion_calib.py:109-110` `.get` + status filter). Fix: STIT-API-hardening
(one key set, `None` values) — listed because it is exactly the shape that
bites the next consumer.

**F-38 [COSMETIC→DISTORTS coverage] `map_phones.split` has no backtracking.**
Producer `stit/ctc_tail.py:186-196`: greedy longest match per position; probe
`abc` with `{a,ab,bc}` → unmapped although `a+bc` decomposes. UPB consumers that
refuse `collapsed` turn this into counted abstentions (safe direction);
`eos_label_dump`'s STIT path (F-2) does not refuse. Fix: STIT (DP decomposition)
or document greedy-only in the docstring.

**F-16 [DISTORTS] Three segmentations, one name.** Producer `stit/phonetics.py
:96-97` (whole-string geminate merge across words) vs `stit/ctc_tail.py:151-158`
(per-word) vs `stit/segmentation.py:52-54` (no merge, prefix-keeping) —
probe table in my working notes: `la a`, `patta`, tones, prenasals, tie
affricates and `aga:` all segment differently across the three. Consumers
inherit whichever they import: `select.units_of:91-95` (dose coverage),
`phonetics.calibrate/compare` via `secondary_outcomes.py:67,223`,
`independent_per.py:52` (whole-string), `recognition` (contract segments).
Within-tool comparisons stay valid; cross-tool phone/context counts do not.
Fix: STIT-API-hardening (make `phonetics.segment` word-aware or deprecate the
whole-string merge; pin a divergence test) + document per call site which
segmentation a count uses.

**F-17 [DISTORTS] `genaudio.nphones` ≠ `expected_phones`.** Producer
`stit/genaudio.py:66-73` vs `stit/ctc_tail.py:151-158` (probe: affricate 4 vs
3, ˑ counted, `tt` 2 vs 1). `sec_per_phone` in every `observe-audio` output
(`stit_stop_summary.py:18,77` relaying it) is therefore not comparable with
`boundary_gaps` `sec_per_phone_ratio` (`boundary_gaps.py:228-232`, which uses
`expected_phones`) or with CTC phone counts. Fix: STIT (one `nphones` built on
`expected_phones`, or rename to `n_base_chars`).

**F-37 [COSMETIC] `phonetics.canon` sequential-replace cascade.**
Producer `stit/phonetics.py:65-70`: `DEFAULT_EQUIV` + caller equiv applied by
ordered `str.replace` — a caller mapping `t→s` also rewrites the `t` inside a
previous `ʦ→t͡s` expansion. Underspecified; no in-scope caller passes a custom
equiv that triggers it (all pass None/default).

### B. UPB consumer bugs

**F-2 [DISTORTS; possibly INVALIDATES label-set uniformity] `eos_label_dump`
switches labelling rule per item.** Consumer `experiments/r9/next/eos_label_dump
.py:277-288`: if STIT `map_phones` succeeds, targets = STIT ids (collapsed
**allowed** — no dropped/collapsed check, unlike every other consumer) on the
**unmerged** logp; if any phone is unmapped, targets = `kab_probe.to_ids(
neutral=True)` on **column-merged** logp (`logaddexp` canon, member `=-1e9`).
Two different target sequences and two different acoustics feed one
`prefix_trace`; downstream `eos_replay.label_item/classify` never stratifies by
the recorded `phone_mapping`. Affected: D1 EOS label sets (`ITEMS.jsonl`) and
everything fit on them; the per-item split is determinable only on the worker
(count `phone_mapping` in the items files). Fix: consumer-fix (one mapping +
one lp preparation for a whole run; abstain otherwise).

**F-3 [DISTORTS] `freerun_decomp71b` completeness and offset conventions.**
Consumer `reviews/20261223_a2acoustic/freerun_decomp71b.py`: (i) viterbi `None`
(infeasible/short audio) crashes the batch at :71 (`enumerate(None)` —
probe-confirmed TypeError) instead of the documented `abstain` (only the
unmapped branch returns abstain, :67-68); (ii) a last phone squeezed to zero
frames by forced alignment is labelled `omission` (:72-73), i.e. alignment
failure counts as genuine-omission evidence for the §71b trigger
(`decomp_analyze71b.py:23-26`, denominator = complete+omission only);
(iii) empty IPA ⇒ `len(ids)-1 == -1` matches blank frames ⇒ bogus `complete`
(latent; panels always carry IPA); (iv) `fr_offset = frames − (tend+1)` (:99)
adds a frame that `eos_replay.classify:69-77` does not (it compares
`frames/FPS` to `end_min` directly) — with the ±1.25-frame trigger thresholds
this flips borderline early/late rows. Affected: §71b Part A descriptive rows
(trigger already declared INVALID for measurer reasons; these defects must be
fixed before any recalibrated rerun is read). Fix: consumer-fix.

**F-4 [DISTORTS] `paired_recognition` calibration set leaks across pairs.**
Consumer `experiments/nc1/paired_recognition.py:21,28-29`: module-global
`UNCALIBRATED` is only ever added to, per `items_of` call, for the whole
process. Probe: a second readout marking `xx` valid still inherits `xx` from
the first readout's PARTIAL — later pairs' `ALL_CALIBRATED` denominators are
wrong whenever an earlier pair's readout was PARTIAL on a language a later
pair's readout calibrated. Fix: consumer-fix (per-readout set, returned).

**F-5 [DISTORTS] `independent_content` scores backend abstentions as CER 1.0.**
Consumer `experiments/r9/v2/independent_content.py:69-83`: record status is
never checked; missing/ABSTAINED/ERROR generated records fall through to
`text=""` and `wer_cer(ref,"")==1.0` (producer `stit/asrtext.py:107-113`),
inflating mean CER by the abstention share and conflating recogniser failure
with model emptiness. (Real-side abstention correctly becomes `no_reference`.)
`floor` CER also maps `None→0.0` at :92. Fix: consumer-fix (count status,
exclude like `independent_per.py:49-51` does).

**F-6 [DISTORTS] `secondary_outcomes` takes the valid-language set from the
first run only.** Consumer `experiments/r9/v2/secondary_outcomes.py:97-98`:
`valid` is frozen from the first label's readout and applied to every run;
a language invalid in run 1 but valid later (or vice versa) silently changes
all denominators. Its `P.calibrate(real_rows)` at :67 also passes **no
inventory**, so `representable` cells are never NOT_MEASURED-by-construction
(producer `stit/phonetics.py:199-200` only checks when inventory is given).
Mixing `@raw` and scorer-split runs in one invocation further compares PERs
across two segmentations (:102-107, docstring warns only for contrasts).
Fix: consumer-fix (per-run valid sets; pass inventory; assert homogeneous mode).

**F-7 [DISTORTS] Probe training silently drops zero-frame phones (69/69c).**
Consumers `acoustic_probe69.py:135-136` and `acoustic_probe69c.py:139-140`:
`if j not in feats: continue` with **no counter** — phones the forced alignment
squeezes to zero frames vanish from LDA training and from the reported segment
denominators (sweep69c correctly counts `empty_span` at :110-112, which makes
the omission visible by contrast). Training only on realised phones biases the
calibration AUC optimistic. The §69b AUC already recorded is SUPERSEDED via
F-0, but the bias survives the fix. Fix: consumer-fix (count + report, as in
sweep69c).

**F-8 [DISTORTS] `q_acoustic` silently drops zero-frame tokens; hand-rolled
window.** Consumer `experiments/r9/acq/reuse/q_acoustic.py:131-133` skips
tokens with no frames with no counter anywhere in its output — feature AUC
denominators in `analyse` are invisible. Its `win_mean:76-85` reimplements
`stit.tokens.frame_range` (ceil/floor on centres) instead of reading
`track_info` offsets from the producer (it recomputes `off=win_s/2` from CFG,
:125-126 — exact at 16 kHz here, brittle otherwise). Probe: the two agree
except when a window end lands exactly on a frame centre (q includes it,
tokens excludes it) and on empty spans (tokens returns the nearest frame,
q returns None → token dropped for that feature). Fix: consumer-fix (use
`stit.tokens.pool`, count skips).

**F-9 [DISTORTS] `completion_calib` per-control measured-only denominators.**
Consumer `experiments/r9/next/completion_calib.py:37-45,107-110`: rule shares
are over MEASURED rows per control, but abstention is control-dependent by
construction (cut controls are the ones that can fall below `min_frames`);
items skipped before controls are generated are counted in `skipped` but never
enter rows. Shares across controls are not on a common denominator. Also the
`cut_30` point is 70% of **tokens** (:99, `0.7·len(ids)` via kab `to_ids`
splits) while the docstring says phones (:10). Fix: consumer-fix (report
common-denominator rates with abstentions as not-complete; cut by phone index
via owner).

**F-11 [DISTORTS, latent] `gem_interval` never checks words↔IPA alignment.**
Consumer `experiments/prosody/gem_interval.py:383-430` (plan_row): panel token
`j` is validated against the STIT re-segmentation, but word timings are taken
as `words[wi]` with only a bounds check — if `words[]` order/count disagrees
with the IPA words, measurement windows shift silently (contrast
`boundary_gaps.reference_item:337-347`, which fails closed on exactly this).
Fix: consumer-fix (copy the identity check).

**F-21 [DISTORTS, small] Two centre definitions in the fr-nasal pipeline.**
Producer-side spans are inclusive `[min,max]` frame lists
(`fr_nasal_export.spans_of:238-239`); the exporter emits `centre_frame` =
middle element (:443) but labels `centre_s = centre·0.02` (:257) — the frame
**start**, 10 ms before the centre it names. `identity_extract.py:97-98`
ignores `centre_frame` and recomputes `(lo+hi)//2`, which differs by one frame
from the median element on even-length spans (probe: `[10..13]` → 12 vs 11),
shifting `identity.window:43-53` boundaries. Fix: consumer-fix (one centre
definition, exported once, used everywhere; rename or offset `centre_s`).

**F-23 [COSMETIC] `acoustic_probe69/69c` pair check is asymmetric.**
Consumers `acoustic_probe69.py:182`, `acoustic_probe69c.py:187` refuse
`mh.dropped/collapsed` but never check `mm`'s; `acoustic_leg.pair_phones:45`
checks both. Today the length-equality + single-diff checks backstop every
case I could construct, so this is latent, not active. Fix: consumer-fix
(check both, as in acoustic_leg).

**F-12 [DISTORTS, edge] `listening_gallery` mixes instruments and norms.**
Consumer `experiments/prosody/listening_gallery.py`: (i) fallback path writes
`stit.audio.analyze` fields (`lead_sil_est/trail_sil_est`, truncated-k clock,
producer `stit/audio.py:65-68`) into the same `lead_s_est/trail_s_est` fields
as `speech_bounds` (full-length clock) at :233-240 — the `instrument` list
records which, but downstream readers of the field alone cannot tell ±20 ms
apart; (ii) its structural content verdict uses `_norm_tokens:314-319`
(hand-listed punctuation, **no Unicode normalization**) instead of producer
`stit.content.norm:34-38` — probe: decomposed `cafe+U+0301` vs precomposed
`café` is equal under `content.norm`, unequal under `_norm_tokens` ⇒ false
FAIL `content_mismatch_same_length` (:371-374). Fix: consumer-fix (use
`content.norm`; suffix fallback fields or record instrument per field).

### C. Underspecified contracts (neither side wrong on paper; the seam is unpinned)

**F-18 [COSMETIC→DISTORTS near thresholds] Same field names, different clocks.**
Producer `stit/acoustic.py:85-105` vs `stit/speech_bounds.py:90-98` vs
`stit/audio.py:60-68`: `lead_s_est/trail_s_est` differ by the partial-frame
remainder (probe: 7 ms on a 1.807 s clip; up to 20 ms generally) and by the
silent-branch convention (AC: truncated `k·fs`; SB: exact total). Consumers
are internally consistent (`build_trim_manifests_sb.py` vs
`build_trim_manifests.py` are separate tools whose disagreement is the point
of the comparison, documented at `build_trim_manifests.py:28-35`), but any
cross-tool threshold (pad 0.15 s / saving 0.10 s in both trim tools) flips
borderline rows. Fix: doc (state remainder convention per module; prefer
distinct names or a `clock` field).

**F-19 [COSMETIC today, trap tomorrow] `eos_margin` first-crossing vs serving
countdown.** Producer `stit/eos_margin.py:42,56,71` (12.5 Hz default, no
countdown) vs UPB `experiments/r9/next/eos_replay.py:40-53` (countdown
parameter, default 1). No UPB consumer of `eos_margin` exists in scope (grep:
zero), and UPB's own terminal-slot convention is documented and consistent
(`stop_frame` returns frames *kept*; `classify` compares `frames/FPS`).
If anyone wires `eos_margin` to Pocket dumps with countdown > 1, stop times
read `(countdown−1)` frames early (probe: 0.16 s at countdown 3). Fix: doc +
producer parameter (`countdown`) or explicit "first crossing, not stop" naming.

**F-25 [DISTORTS, latent] `boundary_gaps` reference `words[].word` alphabet.**
Consumer `experiments/prosody/boundary_gaps.py:604` segments `w["word"]` with
`expected_phones`; the identity check against the row IPA (:345-347) only
fires when the row carries an IPA field. If a manifest's `words[].word` were
orthographic, `sec_per_phone_ratio` denominators become letter counts while
gaps (from timings) still measure — silently. No in-scope manifest proves
either alphabet (NOT-verified on worker pools). Fix: consumer-fix (require
the IPA identity check, or declare the field's alphabet in the schema).

**F-30 [DISTORTS, latent] UPB encoder segmentation is a fourth segmentation.**
`upbn/phonetics_v2.py:225-265` (NFC, stress attaches forward `ˈp`, tones
attach to their vowel, `:` stays its own segment, `tt` stays two phones,
prefix-modifier handling only for `ᵑᶢ` in v2) vs STIT's three (probe table
in F-16). Panel token indices `j` in the fr/probe pipelines live in STIT
`expected_phones` space; encoder positions live in UPB space. Today no
consumer joins the two index spaces (identity/fr pipelines use STIT context;
`encoder_context_probe` asserts against its own labels), but nothing prevents
a future join-by-index bug of exactly the S69-04 kind. Fix: doc + the canonical
`phone_spans` helper below should record segmentation identity per item.

**F-27 [COSMETIC] `recognition` edges with no consumer yet.**
Producer `stit/recognition.py:132-144` (token = segment, even for multi-phone
tokens, probe: `"tʃa"` stays one segment), `:174-193` (window ties → earliest
end), `:242-307` (`observe` clusters by `item`, not speaker). No UPB consumer
in scope, so no current impact; pin before first use.

**F-33 [COSMETIC] `eos_label_dump.energy_end` ≈ but ≠ STIT energy masks.**
Consumer `experiments/r9/next/eos_label_dump.py:89-109` reimplements the
35 dB-relative end with `>=` floor (producer `stit/audio.py:52` and
`stit/speech_bounds.py:88` use strict `>`), a ≥2-frame run rule, and its own
absolute `1e-4` RMS floor. Differences are ≪ the D1 rule's 0.5 s tolerances
(`eos_replay.label_item:95-116`), but it is a fourth energy-end definition in
a codebase that already has three. Fix: consumer-fix (call
`stit.speech_bounds.measure`, record its fields).

**F-29 [DISTORTS, UPB-internal analogue] EOS terminal slot + REPA sub-frames.**
`upbn/` imports **no STIT at all** (grep: empty) — these are internal
contracts that interact with STIT clocks only via the 12.5 Hz assumption:
(i) `upbn/train.py:181-253` collate adds one terminal EOS slot
(`t_max = max_n+1`, mask False there and on all padding); `native_loss`
recovers exactly one EOS position per row via the shifted-mask trick — correct
for `n ≥ 1`, but a zero-length latent row contributes no EOS term and no
warning, and the trick silently breaks if `t_max` ever stops being `max+1`.
`objective3.anchor_terms:270-285` replicates the shifted mask correctly.
(ii) `upbn/train_repa.py:49,78-85` maps teacher frames to latents by ordinal
chunking (`SUB=4` from sample 0, no centre alignment): wav2vec2 frame count
vs `4·n_latent` mismatch is masked at the tail but head alignment is assumed,
so a ±1-frame rate/rounding offset shifts every sub-frame target. Fix:
UPB-internal (assert `n_teacher ≈ 4·n_latent` per item; document slot
convention next to `collate`).

**F-36 [DISTORTS, latent] Text-exclusion normalization has no NFC.**
Producer `stit/select.py:97-98` and consumer `experiments/s1/build_dose.py`
(exclude texts `" ".join(lower().split())`) use identical formulas — but
neither normalizes Unicode, so an eval text stored decomposed and a pool row
stored precomposed compare unequal and the leakage exclusion misses.
`test_stit_contract.py` exercises the happy path only. Fix: producer+consumer
(NFC in `_norm_text` both sides, pin a decomposed/precomposed test).

**F-20 [DISTORTS reproducibility] STIT revision is not recorded by paired tools;
pin and local HEAD disagree.** Producer `stit/paired.py` at pin (v3:
`missing`/`value_range`/`attempted_population_upper`, rule-of-three over
units, :89-209) vs local HEAD (older: `3/items_used`, no attempted bound —
git diff verified). Consumers `experiments/nc1/paired_recognition.py:101-104`
and `stit_stop_summary.py:70-77` import whatever `stit.paired` is on
PYTHONPATH and record no revision; numeric intervals are identical across
revs, binary no-change intervals are not (no current gate reads the binary
interval — `retention_curves.py:663-696` cap gate uses count/rate deltas,
verified). Same class: `boundary_gaps/fr_nasal/gem_interval._import_stit`
fall back to `~/upb-runtime/stit/current` after the pin path (recorded in
output `stit_module`, so detectable); `q_acoustic/completion_calib/
eos_label_dump/independent_content` hardcode unpinned `~/stit-integration/src`
and record **no** STIT identity at all; `run_causal_readout.py:131-137`
defaults to `current` likewise. Fix: consumer-fix (record resolved
`stit.__file__` + `git rev-parse` or module hashes, as `boundary_gaps` does;
fail closed on unexpected path).

### D. Calibration issues (contract correct, thresholds/instrument fit is the problem)

**F-34 [DISTORTS] `freerun_decomp71b` completeness tolerance mixes clocks.**
Consumer `freerun_decomp71b.py:71-77`: CTC last-phone end `(last+1)·0.02`
compared to `speech_bounds` end `+0.15 s`. Both clocks use `[i,i+1)·20ms` by
convention, but a CTC frame is a receptive-field peak, not an RMS span, and
`speech_bounds` can end a breathy final phone early — the ±0.15 s absorbs
convention, not calibration. This is the likely mechanism behind §71b's
`complete 0/23` (STATE.md), but that diagnosis is **not verified** locally
(no audio/models here). Fix: calibrate the tolerance on real speech with
known ends before reading triggers (docstring already says descriptive —
hold that line).

**F-26 [COSMETIC] `boundary_gaps` proxy does not mirror `speech_bounds` exactly.**
Consumer `experiments/prosody/boundary_gaps.py:454-523` claims to mirror
`measure` "exactly" (:456) but first deletes active runs shorter than
`min_run_frames` (:477-490, bridging clicks) before deriving gaps — probe:
a 20 ms click inside a pause becomes one 0.96 s gap instead of two gaps
split at the click. Bridging is defensible; "exactly" is not. Its ≥3-levels
guard (:466) also diverges from the producer for 1–2-frame clips (both
effectively unreachable in practice). Fix: doc/rename, or drop the bridging
to match the producer mask.

**F-35 [COSMETIC] `acoustic_leg.decide` medians have per-source denominators.**
Consumer `reviews/20261223_a2acoustic/acoustic_leg.py:137-138`: each source
median is over the pairs scored for that source, with no `n` beside it; the
≥50% coverage gate (:134) bounds but does not equalize denominators.
`decide69c` has the same shape (:228-236 reports `n` for calibration only).
Fix: consumer-fix (record `n` per median — cheap, and S69 reruns will want it).

### Consumers verified contract-correct (positive controls)

- `boundary_gaps` forced path: owner-based spans, dropped/collapsed refused,
  coverage gate, frame-clock check, `verify` recorded-not-gated
  (`boundary_gaps.py:694-728`) — the model consumer.
- `fr_nasal_export`: own neutral `to_ids` with owner, 1-phone→1-phone index
  preservation stated and enforced, unlocated tokens emitted and counted
  (`fr_nasal_export.py:125-154,229-235,437-446`); only F-21 mars it.
- `acoustic_leg` (post-fix): both-side collapsed/dropped refusal, diff in
  token space matching viterbi token indices, zero-frame span → `None`
  secondary (not a silent zero) (`acoustic_leg.py:37-91`).
- `build_trim_manifests_sb` / `build_trim_manifests`: producer `None` ends →
  verbatim, exact-file-seconds trail recomputed and documented
  (`build_trim_manifests_sb.py:134-149`, `build_trim_manifests.py:73-98`).
- `content_frames.py:26-34`: correctly **BLOCKED_ON_PIN** — `stit.continuation`
  does not exist at the pin; fail-closed instead of falling back.
- `completion_calib.phone_frame:48-50` / `eos_label_dump.prefix_trace:151-180`:
  token-index and extended-state usage internally correct (the latter is a
  deliberate best-path fork of STIT's sum-over-paths prefix, documented
  :154-157 — two different "prefix" semantics under one name; see F-2 note).
- `tests/test_acoustic_leg69.py:91-108` regression genuinely distinguishes
  the conventions (old `s==2j+1` reading gives M_hostspan 0.0 ≠ −1.0).

## STIT's own tests: what is pinned, what is not

Pinned well at the pin (test files in the pin tree): CTC forward vs brute
force incl. repeats (`test_ctc_tail.py:42-61`), forward-backward/deletion/
wildcard vs edited-sequence likelihoods and brute force (:217-277),
`verify` cut/one-missing/fit-floor behaviour (:108-140), `expected_phones`
cross-word vs within-word (:150-152), mapping rules recorded, declared drop
counted, `strip_marks` off, NFC-insensitive mapping, collapsed/dropped lists
(:155-193,301-304), `speech_bounds` boundaries/quiet-case/hybrid anchoring
(`test_speech_bounds.py`, 10 tests), `phonetics` segment/align/two-sided
counts/calibrate/compare gating (`test_phonetics.py`), DSP track time bases
and `tokens.frame_range` never-empty (`test_features.py:167-280`),
`eos_margin` censoring and denominators (`test_supervision.py:221-276`),
paired v3 attempted-population bounds (`test_paired.py:98-141` — these pin
the pin's `3/units` semantics that HEAD lacks, F-20), recognition
window/leak/contract-compare (`test_regress.py:162,389,658`), acoustic
measures (`test_regress.py:42`).

Unpinned — candidates for a canonical `phone_spans` helper + contract tests
(STIT has **no packaged path+owner → per-phone spans function**; every UPB
consumer hand-rolls it: `boundary_gaps.words_from_viterbi` (word-level),
`fr_nasal.spans_of` (inclusive `[min,max]`), probes' `s==j` frame lists,
`q_acoustic` frames dict — with at least three empty-span conventions:
absent-key, `None`, and omission):
1. `phone_spans(path, owner, frame_s) -> {phone: (start_s, end_s_exclusive,
   centre_frame) | None}`: pin target-index semantics, split-owner phones,
   dropped phones (no tokens ⇒ `None`, never shifted indices), zero-frame
   phones ⇒ `None`, repeated phones across words, blank-only frames, and
   **one** centre definition (median element vs midpoint — F-21).
2. `viterbi_states`: exact path values incl. blank positions, `k < L`,
   blank-in-targets raises, tie end-state preference.
3. `verify` key-set invariance across abstain paths; `verify_ipa` `L`
   semantics (phones vs tokens); `margin_per_phone` with `n_phones ≠ L`;
   `prefix_rate` when no non-blank argmax (`speech=0`).
4. `map_phones`: owner after a declared drop, multi-token equiv owner,
   split completeness (backtracking), NFC-colliding inventory, equiv
   fallthrough when its token is missing.
5. Segmentation divergence pin: `expected_phones` vs `phonetics.segment` vs
   `segmentation.segments` on one string battery (geminate cross-word, tone,
   stress, prenasal, tie, `:`) — decide which behaviours are contract.
6. `genaudio.nphones` vs `expected_phones` count equivalence (or rename).
7. `speech_bounds`/`acoustic` exact boundary inclusivity + rounding +
   partial-frame remainder; not-found `None` fields as a schema assertion.
8. `eos_margin` countdown semantics (or explicit first-crossing naming);
   `frame_rate` default documented as Pocket-specific.
9. `recognition.window` tie-break; `hyp_segments` multi-phone token handling.

UPB test doubles encoding producer contracts (fix alongside): gallery fake
`speech_bounds` returns `speech_end_s_est = len/sr` when not found
(`tests/test_listening_gallery.py:57-67`) where the producer returns `None` —
it masks exactly the None-handling it exists to exercise; `test_boundary_gaps`
FAKE_STIT viterbi always returns `None` (forced path untested end-to-end) and
`words_from_viterbi` is only tested with identity owner (split-owner case
untested); `test_retention_curves` fake `compare` returns
`interval95=[min,max]` of per-unit diffs (:32-54) — same shape, different
semantics from the real t/boot interval its verdict tests consume;
`test_stit_contract.py` and `test_build_dose_rebuild.py` `importorskip` the
pin-only modules, so on a machine without the pin they skip silently rather
than fail (acceptable locally, but the pin contract then has no CI signal).

## NOT-verified (needs DGX audio/models or worker trees)

- Deployed DGX copies of the §69-family consumers and `kab_probe.py` /
  `kab_probe_score.py` (worker staging, not in this repo): whether they carry
  the pre-fix `2j+1` code, and `kab_probe.to_ids` owner/neutral semantics
  assumed by `q_acoustic`, `completion_calib`, `eos_label_dump`,
  `identity_extract` (F-2 path split cannot be quantified without the dumps).
- Whether the lv60 vocab contains NFC-colliding tokens (F-13) or a non-`<pad>`
  blank (F-14); actual `phone_mapping` distribution in EOS label sets (F-2);
  §71b `complete 0/23` mechanism (F-34); serving EOS countdown value (F-19/F-3).
- Real-audio behaviour of every fix direction above (trim flips, gallery QC
  verdicts on real packs, gap classes on real word timings, `words[]` alphabet
  in current pools — F-25, gem panel word/IPA agreement — F-11).
- `stit.continuation.content_end` index semantics used by
  `experiments/r9/eos/content_frames.py:59-64` (module absent at pin; the
  HEAD copy's contract was out of scope and is on the divergent branch).
- ZIPA/Omni runner records, `score_recognition.py` splitter output, and the
  `CELLS` floor file behind `independent_per.py:39-40` (external artifacts).
- UPB `tests/` were not executed in this audit (read-only task); correctness
  claims about tests are from reading them plus the synthetic probes in
  `/tmp/contract_probe/probe{1,2,3}.py` (Mac-local, pin extract at
  `/tmp/stit_pin_audit`).




===== END OF INPUT. Files inlined above, in order: reviews/20261223_mac_research/CONTRACT_AUDIT.md =====
First line of your answer: state whether you can see this END OF INPUT marker and the file count (1).