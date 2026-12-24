# Language completeness-measurer audit — what is already calibrated, per language

Date: 2026-12-24. Role: evidence audit (read-only, Mac-local). Question: after the
PT recognizer failures (D2 lv60 battery LOCK_FAILED; D2B pt-BR-native head
LOCK_FAILED), which UPB languages/panels already have a calibrated
speech-completeness measurer that an independent EOS completeness battery could
reuse — and what calibration is still missing per language?

## Verdict (read this first)

**No language has a calibrated `verify()` completeness battery.** The only
DROP_LAST-style completeness batteries ever run are the two PT batteries, and
both failed their unchanged lock (recall ≥ 0.90, pooled false-complete ≤ 0.10):

- D2 v3 (lv60 XLSR-53-espeak snapshot `ae45363b…` + STIT pin `stit.ctc_tail.verify`
  `p_complete`, 185/196 PT rows measurable): LOCK_FAILED, 0/912 tau feasible;
  best-Youden tau 0.0911 gives recall 0.735 and pooled false-complete 0.190,
  with DROP_LAST1 false-complete 0.561 (`reviews/20261223_night/D2_RECEIPT.md:101-114`).
- D2B (pt-BR CTC head on frozen XLS-R-300M, VAL PER 0.367; battery under the same
  v3 lock): LOCK_FAILED, 0/4493 tau feasible; PT-only descriptive slice recall
  0.913 but DROP_LAST1 false-complete 0.827 and WRONG_FINAL 0.816
  (`reviews/20261223_night/D2B_RECEIPT.md:16-20,64-81`; summarised in
  `FINDINGS.md:712-720`).

What *does* exist per language is weaker and different in kind: (a) a greedy-decode
PER real-speech floor for the campaign recognizer
(`facebook/wav2vec2-xlsr-53-espeak-cv-ft` @ `2c73378`, `docs/PINS.md:21`), which
certifies "the recognizer can read this language" but says nothing about
detecting a missing final phone; (b) STIT `content_missing` registry cells
validated on 25 sentences/language for cs/de/en/es/fr/it only
(`docs/STIT_CAPABILITY_MATRIX.md:58`); (c) per-contrast identity rules
(posterior-ratio probes, `experiments/r9/next/identity_calib.py:32` gates
AUC ≥ 0.90, BA ≥ 0.85, ≥20 tokens/class/half) for a few contrasts; and (d) one
20-row French completion calibration that separates complete from cut-30 but
accepts wrong-final and babble-tail controls (`STATE.md:1146-1147`,
`docs/PROSODY_AND_DURATION.md:29,86`).

The credible path to an independent battery is therefore **not** "reuse a
calibrated measurer" — there is none — but "run the D2 battery construction
(COMPLETE_REAL / TRUNC_ONLY_30 / DROP_LAST1 / DROP_LAST2 / WRONG_FINAL +
LAST1/LAST2 controls, attempted denominators, unchanged gates) in a language
where the lv60 inventory covers the battery panel and the finals are
phonetically salient". EN is the strongest candidate (native lv60 language,
validated content_missing, PER floor passes), followed by DE, IT, ES, CS, FR;
HI is blocked at the PER floor (> 0.30 ⇒ UNCALIBRATED) before any battery
question arises; PT stays blocked until a verified pt-PT corpus exists
(`reviews/20261223_night/D2B_RECEIPT.md:50-62,77-81`).

## Method and sources searched

Mac-local reads only; no worker code, audio, or model was touched.

- `FINDINGS.md`, `PLAN.md` (EOS/completion passages), `STATE.md` (floor and
  completion-calibration lines).
- `docs/SUPERVISED_TRACK.md` §§10–11 (floor rule), 17–20 (FR floor), 31–34
  (DE/ES), 39 (PT floor), 69/69b/69c/70/71–71b (lv60 contrastive measurer,
  layer probes, EOS TF cells); `docs/REVIEW_STATUS.md:17` (recognizer stage
  PROVISIONAL; floor > 0.30 ⇒ UNCALIBRATED); `docs/PINS.md:14,21` (STIT pin
  `8b9631f3…`, recognizer snapshot); `docs/STIT_CAPABILITY_MATRIX.md:58,64-66,72-73`
  (content_missing, speech_bounds, ctc_tail, repetition triage);
  `docs/RESEARCH_TOOLS.md:1458,1505-1506` (`verify` recorded-not-gated; single
  EN `p_complete 0.38` example); `docs/EOS_PLAYBOOK.md` §§2–3 (trajectory
  labelling depends on recognizer-calibrated languages); `docs/PROSODY_AND_DURATION.md:29,86`.
- `reviews/20261223_night/D0_RECEIPT.md`, `D1_RECEIPT.md`, `D2_RECEIPT.md`,
  `D2B_RECEIPT.md`, `D2_DESIGN_NOTE.md`, `D2B_DESIGN_NOTE.md`,
  `D3_DESIGN_NOTE.md`, `WORDS_COVERAGE_RECEIPT.md`; battery scripts
  `d2_calib_battery.py` / `d2b_calib_battery.py` (class definitions, lock rule).
- Neon consultations on the D2 amendment (`reviews/20261223_neon_night/RECONCILIATION_d2amend.md`):
  measured-denominator + DROP_LAST1-exclusion amendment **rejected**; gates and
  attempted denominators stand.
- Scorer code: `experiments/nc1/paired_recognition.py:27-34,75-81,129`
  (`valid_languages` → `recogniser_calibrated`), `experiments/prosody/retention_curves.py:97,207`
  (floor ≤ 0.40 default — note the threshold inconsistency, §Confounders),
  `experiments/r9/next/identity_calib.py:32`, `runtime/probe/kab_probe_score.py`
  (tail verdict export), `experiments/r9/v2/independent_per.py` (ZIPA independent
  PER, floor ≤ 0.40).

Classification used below, per language × instrument:

- **MEASURED-calibrated** — a two-sided real-speech calibration with stated
  recall/false-alarm (or PER floor) numbers on a named panel, speaker-disjoint
  where the instrument claims it.
- **PROVISIONAL** — measured on real speech but n small, control missing,
  speaker-disjoint unverified, or code/component review open.
- **ABSENT** — no measurement found in the searched record (worker-only JSON
  not read counts as ABSENT-with-caveat, listed under NOT verified).

## Three instruments that must not be conflated

1. **Greedy PER floor (campaign scorer).** The pinned recognizer decodes real
   reference recordings; a language is "calibrated" for PER readouts when its
   floor passes. Two thresholds are in simultaneous use: **0.30**
   (`docs/SUPERVISED_TRACK.md:183` — "hi, xh, yo today" are UNCALIBRATED;
   `docs/SUPERVISED_TRACK.md:223` French rule 1; `docs/REVIEW_STATUS.md:17`)
   and **0.40** (`experiments/prosody/retention_curves.py:97` default;
   `experiments/r9/v2/independent_per.py` ZIPA cells). The stage itself is
   PROVISIONAL as code (`docs/REVIEW_STATUS.md:17`). A passing floor licenses
   PER comparisons on generated audio; it does **not** certify that
   `p_complete` separates complete from one-phone-short audio — PT is the
   proof: PT has a valid PER floor 0.223–0.229 (§39,
   `docs/SUPERVISED_TRACK.md:2014`) yet both completeness batteries failed.
2. **`stit.ctc_tail.verify` posterior-end score (`p_complete`).** Score =
   `end_posterior(prefix_forward(logp, targets))[L]` under a uniform prior over
   end position; `fit`, `margin_raw`, `expected_missing`, `k_hat` are audit
   fields, the lock uses `p_complete` only (D2 design note, Measurer section).
   At the STIT pin the fields are "recorded, not gated (uncalibrated at the
   pin)" (`docs/RESEARCH_TOOLS.md:1458`); the one published EN example records
   `p_complete 0.38`, verdict `missing`, on an item whose forced alignment was
   otherwise complete — i.e. a false-incomplete at any tau ≥ 0.38 in the only
   language with a published example (`docs/RESEARCH_TOOLS.md:1505-1506`).
3. **Layer probes / identity rules.** Frozen lv60 hidden-layer segment features
   + LDA/logistic rules calibrated speaker-disjoint on real speech
   (`experiments/r9/next/identity_calib.py:32`; §69c front-end selection,
   `docs/SUPERVISED_TRACK.md:3272-3285`). These measure *which phone* was
   realised at an aligned span, not *whether the utterance ends*. The PT
   §69c lock (layer 6, mean pooling; overall held-speaker AUC 0.926–0.960,
   ɐ pair 0.937–0.970) is a front-end lock for nasal/oral identity, and its
   steered-cell verdict still read INCONCLUSIVE-measurer-calibration on the
   anchor IQR gate (`reviews/20261223_night/D1_RECEIPT.md:18-25,34-44,77-88`).
   No layer probe has ever been calibrated as a completeness detector.

Historical precedent (different model line, same lesson): "No completion rule
passed its controls (Kabyle: half of the complete recordings judged incomplete;
later speech makes 14–24 % of truncated items look complete)"
(`FINDINGS.md:266-267`). Completeness false-incompleteness on real speech and
false-completeness under suffix substitution are both measured failure modes
of uncalibrated rules, not PT-specific curiosities.

## PT — the only battery language: ABSENT (two measured failures)

| instrument | panel | measured result | class |
|---|---|---|---|
| lv60 `verify` `p_complete` (D2 v1→v3) | `replay_pvdeespt_trim` PT rows, 196 items / 28 speakers / 0.79 h (`D2_RECEIPT.md:149-151`) | v1: 138/196 (70 %) row-level mapping abstention capped attempted recall at 0.30 (`D2_RECEIPT.md:18-22`). v3 (declared equiv {U+028A U+0303 → U+028A}): 185/196 measurable; LOCK_FAILED; best-Youden recall 0.735, pooled FC 0.190; per-defect FC TRUNC_ONLY_30 0.000, WRONG_FINAL 0.056, DROP_LAST2 0.143, **DROP_LAST1 0.561**; LAST1/LAST2 control complete-rates 0.776/0.806 show the same ~0.73–0.81 ceiling (`D2_RECEIPT.md:101-114`) | MEASURED **negative** — instrument ceiling, not protocol |
| lv60 `verify` separation (measured rows, D2 v1) | 58 measured rows | AUC complete-vs-defect: TRUNC_ONLY_30 0.999, DROP_LAST2 0.890, WRONG_FINAL 0.907, **DROP_LAST1 0.715** (margin_raw 0.717 — no better statistic) (`D2_RECEIPT.md:23-34`) | MEASURED (descriptive) |
| pt-BR CTC head on frozen XLS-R-300M (D2B) | FLEURS pt_br TRAIN 3170 rows/11.39 h, VAL 914/3.19 h, 75 phones, zero phone-tuple/PCM overlap vs battery (`D2B_RECEIPT.md:3-7`) | VAL PER 0.367 @epoch54, above the 0.25–0.30 gate (`D2B_RECEIPT.md:13-18`); battery LOCK_FAILED pooled (0/4493 tau; 2090 mapping abstentions/label from pooled out-of-inventory languages); PT slice: recall 0.913 @ pooled tau but DROP_LAST1 FC 0.827, WRONG_FINAL 0.816; PT-only best-Youden recall 0.668 @ FC 0.230 (`D2B_RECEIPT.md:64-76`). Encoder unfreeze arms destroyed the head (joint PER 0.713; frozen-head diverged PER 1.000) (`D2B_RECEIPT.md:34-41`) | MEASURED **negative** (dialect-confounded) |
| Layer probe (identity, not completeness) | same 196 pool, speaker split md5(speaker)%3 | Locked front-end layer 6 mean; overall AUC ≥0.926 all layers; only ɐ pair gated (171 held, AUC ≥0.937); other nasal pairs <30 held segments — lock is overall+ɐ only (`D1_RECEIPT.md:34-44,65-67`); LOVPO transfer asymmetric (fit-ɐ→rest 0.83–0.89, fit-rest→ɐ 0.54–0.69) (`D1_RECEIPT.md:131-134`) | MEASURED-calibrated (identity, ɐ+overall only) |
| PER floor (greedy) | PT panel (100 recs in §39 design) | Floor 0.223–0.229 (valid, < 0.30); W2 zero-shot 0.367 (`docs/SUPERVISED_TRACK.md:2014`) | MEASURED-calibrated (PER only) |
| STIT `content_missing` cell | — | "pt not tested" (`docs/STIT_CAPABILITY_MATRIX.md:58`) | ABSENT |

Root-cause anatomy that any new-language battery must pre-empt
(`D2_RECEIPT.md:124-156`, Phase-0 autopsy):

- False negatives concentrate in the final-phone class: nasal_vowel 6/7 (86 %),
  nasal_glide 4/5; last-phone inventory dominated by reduced vowels
  ɐ 51, ʊ 39, ɨ 17 (107/185), ʃ 41, ɹ 16, ʊ̃ 7. DROP_LAST1 false-completes:
  oral_vowel 75/113 (66 %), obstruent 24/41 (58.5 %)
  (`D2_RECEIPT.md:132-144`). PT finals are mostly reduced vowels 0–60 ms vs
  80 ms Mimi frames; canonical G2P emits phones speakers routinely
  reduce/delete (`D2_RECEIPT.md:140-144`) — a canonical-target confound on
  top of the recognizer confound. Excised durations were not stored in v3
  output, so duration stratification is still an open measurement
  (`D2_RECEIPT.md:143-144`).
- Prefix drift: 28/185 items have REAL < tau ≤ LAST2 — full-sequence fit fails
  where tail-only fit succeeds on long items (median 133 phones)
  (`D2_RECEIPT.md:145-148`). Long utterances lose recall independent of the
  recognizer.
- The pool PT slice *is* the battery (196 rows, no text field, zero disjoint
  in-pool training data); Neon preconditions (≥1.5 h clean, speaker+text
  disjoint) were not met in-pool (`D2_RECEIPT.md:149-156`). Word-timing re-join
  recovers 3/196 rows (1.5 %) (`reviews/20261223_night/WORDS_COVERAGE_RECEIPT.md`).
- Dialect binds D2B: FLEURS has no pt_pt config; HEAD3 is a pt-BR recognizer
  scored on a pt-PT battery; the lock "characterizes the dialect confound, it
  cannot certify a PT-native instrument" (`D2B_RECEIPT.md:43-54`). The
  declared next step is a verified pt-PT corpus (canonical Common Voice pt-PT
  locale, CC0, accent/speaker metadata) with unchanged gates
  (`D2B_RECEIPT.md:55-62,77-81`); HF CV17 exposes no parquet conversion and
  CV18 is gated — procurement is part of the cost, not a detail
  (`D2B_RECEIPT.md:55-58`).

## Per-language evidence (en / it / de / es / cs / hi / pt, plus fr for reference)

Shared facts for the parent languages: G1 pool composition (CTRL-3000 filtered
subset of the 11,412-row `r9pool7s` manifest) is cs 602 / en 523 / hi 376 /
it 428 / sw 623 / xh 145 / yo 303 rows (`docs/SUPERVISED_TRACK.md:1288`).
The preservation panel is `panel_test8` (12 units/language) plus per-language
100-row panels where built (§31–§39). `valid_languages` in every readout JSON
is produced on the worker by the campaign scorer and consumed by
`experiments/nc1/paired_recognition.py:27-34` — the Mac record states the
*rule* (floor > 0.30 ⇒ UNCALIBRATED) and the resulting calibrated sets, but
the numeric per-language floors for cs/en/it live in worker `recognition.json`
files, not in Mac docs (see NOT verified). STIT `content_missing` validation
used the worker-B registry `recogniser_registry_real23.json` (47 validated /
64 rejected cells; 25 sentences/language; pt not tested)
(`docs/STIT_CAPABILITY_MATRIX.md:58`) — a greedy-decode phone-presence gate,
not a `p_complete` battery; no recall/false-complete numbers for it are
published in the Mac record beyond the validated-language list.

### EN — MEASURED-calibrated (PER + content_missing); completeness battery ABSENT

- PER floor: passes ("at the recogniser's real-speech floor on cs en it sw";
  `docs/SUPERVISED_TRACK.md:27`). Retention readouts repeatedly use en as a
  calibrated parent (e.g. Δ −0.002/−0.000 at 4,000 steps,
  `docs/SUPERVISED_TRACK.md:856-857`). Numeric floor value: not in Mac docs.
- `content_missing` validated for en (`docs/STIT_CAPABILITY_MATRIX.md:58`);
  `first_phone_bad` also validated for en (same row). `extra_material`
  validated in 22 languages (en presumably among them; per-language list not
  published in Mac docs).
- `verify` evidence: exactly one published EN item — forced coverage 13/13,
  last word ends 3.58 s, but `verify` recorded `fit −0.255`, `p_complete 0.38`,
  verdict `missing`, "recorded, not gated, thresholds uncalibrated"
  (`docs/RESEARCH_TOOLS.md:1505-1506`; tool semantics `:1458`). That is a
  measured false-incomplete signal on generated EN audio at tau ≥ 0.38, and
  the *only* EN `p_complete` number in the record.
- Identity cells: en is a parent language with no new-contrast claim; H1
  false-alarm cells usable for q|k in en (medial FA ≤ 0.15, ≥20 tokens;
  `docs/STIT_CAPABILITY_MATRIX.md` §1, Kabyle-probes-on-European-languages row).
  No EN completeness-relevant identity cell exists.
- lv60 fit: EN is the recognizer's native fine-tune language (XLSR-53-espeak-cv-ft
  is English-fine-tuned; snapshot `ae45363b…` used for D2). Inventory coverage
  of an EN panel is therefore expected — but **not measured**: no EN
  map_phones census exists in the record. This is the cheapest missing
  measurement to close (CPU census, cf. PT census in `D2_RECEIPT.md:68-73`).
- Finals character: EN utterance-final phones are mostly full vowels/stops/
  fricatives, not PT-style reduced vowels — the D2 autopsy failure class is
  structurally weaker, though unstressed final syllables and final-stop
  release variation remain a stated risk to measure, not assume away.

### IT — MEASURED-calibrated (PER + content_missing); completeness battery ABSENT

- PER floor: passes (`docs/SUPERVISED_TRACK.md:27`; calibrated parent in
  retention gates, e.g. +0.014/+0.020 at 4,000 steps,
  `docs/SUPERVISED_TRACK.md:856-857`). Numeric floor: not in Mac docs.
- `content_missing` validated for it; `first_phone_bad` validated for it
  (`docs/STIT_CAPABILITY_MATRIX.md:58`).
- Identity/probe limits that bear on finals: Italian quantity audited B08 —
  "all quantity spans one frame", UNAVAILABLE as localizer
  (`docs/STIT_CAPABILITY_MATRIX.md` §3, B08 row); consonant length/gemination
  UNAVAILABLE (label-induced) (§2). A DROP_LAST1 battery whose final phone is
  a geminate half or a length contrast would inherit the 1-frame-span problem
  — final-phone stratification must be designed in, not pooled away.
- lv60 inventory: IT is among MLS-validated speaker-similarity languages
  (AUC .988–.999, §3) — a different instrument; no IT map_phones census and
  no IT `p_complete` number exist in the record.
- Finals character: IT words end in full (stressed/unstressed) vowels —
  arguably the most PT-favourable final inventory after EN/DE. Unmeasured.

### DE — MEASURED-calibrated (PER + content_missing + ç identity); battery ABSENT

- PER floor: §31 design measures the floor on the new 100-row panel first
  (floor > 0.30 ⇒ UNCALIBRATED, fail closed) (`docs/SUPERVISED_TRACK.md:1856-1857`).
  Outcome: DE acquired 0.226 → 0.079/0.082 @500 vs FS0 0.205, retention-clean
  points reported (`STATE.md:689-691`); DE@500 EMA PER 0.079 is the named
  parent checkpoint (`docs/SUPERVISED_TRACK.md:1934`). The floor's exact
  value is not quoted in Mac docs; DE is treated as calibrated throughout
  §§33–34 (retention Δ gates on DE).
- `content_missing` validated for de; `first_phone_bad` validated for de
  (`docs/STIT_CAPABILITY_MATRIX.md:58`).
- Identity: ç|x cell is the one quotable new-language contrast cell —
  recall 0.9558, x FA PASS in the §31 readout line
  (`docs/SUPERVISED_TRACK.md:2113`); "DE ç QUOTABLE incl codec"
  (`STATE.md` night-3 receipt summary). This calibrates *identity at an
  aligned span*; it does not calibrate end-of-utterance detection. DE vowel
  length has "no validated instrument" (65,125 `ː` tokens;
  `docs/SUPERVISED_TRACK.md:1869-1872`) and final devoicing is
  "label-categorical only until a voicing probe is calibrated" (same lines) —
  both facts matter for DROP_LAST1 stratification (final devoiced obstruents
  are exactly the weak class in PT: 58.5 % false-complete).
- lv60 census / `p_complete`: ABSENT (no DE battery, no DE `p_complete` number).

### ES — PROVISIONAL (floor measured on n=16; content_missing validated; cells uncalibrated)

- PER floor: 0.146 on **16 utterances**; ZS1 zero-shot PER 0.132 already at
  floor, so PER is a non-inferiority guard only
  (`docs/SUPERVISED_TRACK.md:1859-1861`). Acquired ES reads ~0.09 flat from
  100 steps (`STATE.md:689-691`); gates use ES PER ≤ 0.095
  (`docs/SUPERVISED_TRACK.md:1994`). n=16 is two orders of magnitude below
  the D2 battery's n=196 — the floor number itself is PROVISIONAL evidence
  for battery purposes.
- `content_missing` validated for es (`docs/STIT_CAPABILITY_MATRIX.md:58`).
- Identity cells (`ɾ|r` intervocalic, lenition `β|b, ð|d, ɣ|ɡ`) were to be
  calibrated CPU-first; outcome: "ES cells INCONCLUSIVE" / "cells
  uncalibrated" (`STATE.md` night-2/§31 lines; SEQ gates "PER only tonight"
  pending calibration, `docs/SUPERVISED_TRACK.md:1939`). Spanish rhotic
  frame-level calibration exists but is "not usable for generated speech"
  (exact-frame AUC .75, 83 % one-frame spans;
  `docs/STIT_CAPABILITY_MATRIX.md` §3, B07 row).
- lv60 census / `p_complete` battery: ABSENT.
- Finals character: ES finals are full vowels or salient consonants; lenited
  codas are the weak stratum to stratify.

### CS — MEASURED-calibrated (PER + content_missing); battery ABSENT; probe caveats

- PER floor: passes (`docs/SUPERVISED_TRACK.md:27`); calibrated parent in
  retention gates (Czech +0.033/+0.006 at 4,000 steps,
  `docs/SUPERVISED_TRACK.md:856`). Numeric floor: not in Mac docs.
- `content_missing` validated for cs (`docs/STIT_CAPABILITY_MATRIX.md:58`).
  Note `first_phone_bad` is **not** listed for cs (validated set is
  de en es fr ha it, same row) — a completeness battery should not assume
  onset-symmetric behaviour.
- Contrast-instrument caveats: Czech ř|ř recogniser recall/FA .71/.00 (233 tok),
  centroid AUC .96 class-blind — PARTIAL, "speakers unknown (unseen-speaker
  NOT VERIFIED); acceptance rule changed after seeing tokens"
  (`docs/STIT_CAPABILITY_MATRIX.md` §1). Czech vowel length: recogniser
  recall/FA .73/.01 (920 tokens) — PARTIAL, unseen-speaker NOT VERIFIED (§2).
  Affricates (cs de en it) recall/FA .80–.89/≤.01 — PARTIAL, doc-only cells,
  unseen-speaker NOT VERIFIED (§1). None of these is a completeness
  measurement; they warn that cs span-level evidence is thinner than the
  language list suggests.
- lv60 census / `p_complete` battery: ABSENT.

### HI — ABSENT (blocked at the PER floor)

- PER floor: fails. "a language whose real-speech floor on the recogniser
  exceeds 0.30 is UNCALIBRATED, never 'at the floor' (hi, xh, yo today)"
  (`docs/SUPERVISED_TRACK.md:183`); G1 table: "hi xh yo weakly evaluated"
  (`docs/SUPERVISED_TRACK.md:27`). The §66-era readout still lists {hi, rw, yo}
  as the identical uncalibrated set (`reviews/20261223_night/D0_RECEIPT.md:110-113`).
  No numeric HI floor is published in Mac docs — only the > 0.30 verdict.
- `content_missing`: hi not in the validated set (cs de en es fr it;
  `docs/STIT_CAPABILITY_MATRIX.md:58`). Aspiration recall on real hi speech
  0/45 kept — recogniser UNRELIABLE for that feature (§2, Aspiration row);
  vowel-length recall/FA for hi .16 (unreliable column, §2).
- Identity cells for hi: none found. H1 FA cells do not include hi.
- Consequence: an HI completeness battery under the unchanged gate style
  cannot start — the recognizer cannot read complete HI utterances well
  enough for a recall ≥ 0.90 precondition to be meaningful. HI needs a
  recognizer/floor repair first (different instrument class), not a battery.

### FR — PROVISIONAL completeness calibration exists (reference row)

FR is not in the requested minimum set but is the only non-PT language with
any completeness-style calibration on record, so it anchors the cost model:

- PER floor 0.178 on the same 100 held-out recordings (speaker-disjoint:
  16 eval readers, zero reader/row/text overlap with training;
  `docs/SUPERVISED_TRACK.md:915,202-203`) — the cleanest floor design in the
  record.
- 20-row completion calibration: "separates complete from cut-30 but tolerant
  completion accepts wrong-final and exact completion accepts babble-tail;
  this is not VAD evidence" (`STATE.md:1146-1147`); "accepts some wrong-final
  and babble-tail controls, so it cannot yet gate G1"
  (`docs/PROSODY_AND_DURATION.md:29`); the prescribed fix is a
  length-stratified fixture (short/medium/long/near-cap) with human labels
  and deliberate cut/wrong-final/babble-tail negatives
  (`docs/PROSODY_AND_DURATION.md:86`). No recall/false-complete numbers,
  panel manifest, or tau are published in Mac docs for this calibration.
- `content_missing` validated for fr (`docs/STIT_CAPABILITY_MATRIX.md:58`).
- Warning for battery design: FR finals include nasal vowels — the class
  that was 86 % false-negative in PT (`D2_RECEIPT.md:133`). FR is a harder
  battery language than EN/DE/IT despite its better-documented floor.

### Context rows: SW, KAB (not requested, one line each)

- SW: PER floor passes (0.298; anchor EMA 0.261,
  `docs/SUPERVISED_TRACK.md:838`) but `content_missing` not validated for sw;
  no completeness battery.
- KAB: historical completion-rule failure (half of complete judged incomplete;
  14–24 % false-complete, `FINDINGS.md:266-267`); layer probes validated for
  identity (q|k AUC 1.0 held-out; `docs/STIT_CAPABILITY_MATRIX.md` §1) — the
  canonical proof that identity calibration does not transfer to completeness.

## What exists nowhere (any language)

- **No non-PT DROP_LAST battery.** The D2/D2B battery construction
  (COMPLETE_REAL, TRUNC_ONLY_30 at 0.70×speech-end, DROP_LAST1/2 cut at the
  forced-align start of the last 1–2 phones, WRONG_FINAL substitution,
  LAST1/LAST2 shortened-reference controls; `d2_calib_battery.py:10-16,80-87`)
  has only ever run on PT rows. `d2b_calib_battery.py` reuses the identical
  class set (labels at `:101-108`) — no new defect classes were added there.
- **No internal-omission, repeat/babble, pause-insert, or rate battery**
  anywhere. The classes the EOS question actually needs beyond the tail —
  mid-utterance omission (must flag, not ride prefix momentum), appended
  repeat/babble (must not read as complete), inserted pause (must read as
  complete), rate-warped complete speech (must read as complete) — exist only
  as TF-side EOS manipulations (§71/71b RATE_SLOW/TRUNC_ONLY,
  `docs/SUPERVISED_TRACK.md:3232-3250,3310-3325`), never as *measurer*
  calibration classes. Repetition detectors exist as LAB_ONLY triage with
  synthetic-loop numbers only (loop ≥ .75: 51/60 synthetic, 0/120 real FP;
  "triage signal only, never a verdict";
  `docs/STIT_CAPABILITY_MATRIX.md:72-73`). The D2B design note already
  pre-registers the missing legs as a v4 contract (per-tier gates,
  duration-stratified DROP_LAST1, APPEND_BABBLE/REPEAT_TAIL leg) *if* a
  recognizer ever locks (`reviews/20261223_night/D2B_DESIGN_NOTE.md`,
  Abandonment/branch criteria) — they are designed-for, not built.
- **No calibrated tau for any language.** EN has one item at `p_complete`
  0.38 verdict `missing`; PT has two failed tau searches (912 and 4493
  candidates). `boundary_gaps` forced mode explicitly records
  fit/`p_complete`/`k_hat` ungated (`docs/RESEARCH_TOOLS.md:1458`).
- **No splice-realism controls run.** Fade-out + matched-silence companion
  splices and excised-duration recording are required by the D2B design note
  ("Battery rebuild must RECORD excised durations (v3 did not) and add
  fade-out + matched-silence splice controls (COMPANION_SPLICE) reported
  descriptively") — neither D2 v3 nor D2B recorded them as a reported leg.
- **No transfer validation to generated audio for any completeness lock**
  (there is no lock). D2B design requires fade/silence controls + blind human
  audit on 50–100 generated utterances stratified by `p_complete` before a
  real-speech lock may judge TTS audio (D2B design note, Transfer validation).
  The EN `p_complete 0.38` false-incomplete is on *generated* audio — the one
  transfer data point available, and it points the wrong way.

## Credible path: independent EOS completeness battery under unchanged gate style

"Independent" here means independent of the failed PT path (lv60-on-PT and the
pt-BR head): a battery whose recognizer, panel, and defect splices share no
failure mode with D2/D2B, judged by the same lock rule D2/D2B failed —
complete-recall ≥ 0.90 over attempted positives (abstain = not complete) and
pooled false-complete ≤ 0.10 over pooled defects, min n = 20 per class,
tau selected on battery classes only (`D2_RECEIPT.md:10-14`;
`d2_calib_battery.py:36-38,80-87`). Per Neon’s D2-amendment reconciliation,
any future scoped lock additionally needs **per-class false-complete caps**
(pooled-defect dilution by TRUNC_ONLY_30 is a named hazard) and must not
select its defect scope on the same rows it then locks on
(`reviews/20261223_neon_night/RECONCILIATION_d2amend.md`).

Battery classes (D2 construction, extended with the legs D2/D2B lacked):

| class | construction (from real panel speech) | expected verdict | role |
|---|---|---|---|
| COMPLETE_REAL | full audio vs full IPA | complete | positive (recall denom.) |
| TRUNC_ONLY_30 | audio cut at 0.70 × speech-end (`speech_bounds`) vs full IPA | not complete | defect |
| DROP_LAST1 / DROP_LAST2 | audio cut at forced-align start of last 1 / 2 phones (fade-out + silence-matched companion splice, durations recorded) | not complete | defect (the PT-binding class) |
| WRONG_FINAL | full audio vs final-phone-substituted IPA | not complete | defect |
| INTERNAL_OMIT | 1 word / 3–5 phones excised mid-utterance, splice-closed, full IPA kept | not complete | defect (new) |
| REPEAT_TAIL / BABBLE_TAIL | complete speech + appended repeat or unrelated same-speaker tail | not complete (exact) / flagged | defect leg (new; FR 20-row lesson) |
| PAUSE_INSERT | complete speech + 0.3–0.6 s internal silence at a word boundary | complete | control (new) |
| RATE_SLOW / RATE_FAST | 1.25× stretch / 0.85× compress of complete speech | complete | control (new; §71b RATE_SLOW logic) |
| LAST1 / LAST2 | full audio vs reference shortened by 1–2 phones | complete-for-reference | controls (fit/abstention flags) |

Preconditions before any tau search (each is a measured PT failure turned
into a gate):

1. **Mapping census.** `map_phones` over the whole candidate panel; row-level
   abstention must be small *before* scoring (PT v1 died at 70 %;
   `D2_RECEIPT.md:18-22`). Any equiv rule must be declared, measured, and
   recorded in battery meta — the v2 lesson is that an undeclared or
   self-abstaining rule silently reproduces v1 (`D2_RECEIPT.md:87-99`).
   The ũ NFC collision in the lv60 vocab (ids 191/374,
   `reviews/20261223_night/D0_RECEIPT.md:49-58`) must be reported per pair
   wherever the language has nasalised vowels.
2. **Panel disjointness.** Battery rows speaker+text disjoint from any
   recognizer fine-tune/calibration rows and from the generated rows the
   locked measurer will later judge. FR §11/§20 is the template (16 held-out
   readers, zero overlap, `docs/SUPERVISED_TRACK.md:202-203`). For parent
   languages the G1 pool rows were *training* rows for the anchor models —
   recognizer calibration on them certifies the recognizer, but transfer to
   generated audio still needs the stratified human-audit leg (D2B design
   note, Transfer validation).
3. **Final-phone stratification recorded at build time:** final phone, class
   (reduced vowel / full vowel / obstruent / nasal / liquid), excised
   duration per defect. Gates pooled, but per-class caps + duration tiers
   (salient ≥ 80 ms vs weak < 80 ms) reported — the D2B abandonment criteria
   already define this v4 reading; v3 could not run it because durations
   were not stored (`D2_RECEIPT.md:143-144`).
4. **Length stratification.** Short/medium/long bins (prefix drift hit
   median-133-phone items, `D2_RECEIPT.md:145-148`); per-bin recall reported
   beside pooled recall. The FR prescription (short/medium/long/near-cap
   fixture, `docs/PROSODY_AND_DURATION.md:86`) is adopted verbatim.
5. **Splice realism.** Fade-outs on all cuts; COMPANION_SPLICE controls
   (same cut point, silence-matched pad) reported descriptively so a lock
   cannot ride abrupt-edge cues (D2B design note, Confounders).
6. **Transfer leg before any generated-audio claim:** blind human audit on
   50–100 generated utterances stratified by `p_complete`, disjoint from
   calibration (D2B design note). The single EN generated-audio point
   (`p_complete 0.38`, `missing`) says this leg will bite.

Cost driver (measured anchors, not estimates): D2 design estimated
1–3 s/item at 3 threads → PT 196 rows ≈ 4–10 min CPU, full 3021-row pool
≈ 1–2.5 h (`D2_DESIGN_NOTE.md`, Estimated CPU cost). A 200-item battery in a
new language is therefore a **CPU-minutes-to-one-hour** item once the panel
and census exist; the expensive parts are panel assembly/disjointness proof
and (for PT/HI) corpus/recognizer repair, not scoring. D2B’s training-side
spend (~2.65 GPU-h including two killed fine-tune arms and OOM incidents,
`D2B_RECEIPT.md:83-96`) is the cost of the *recognizer-repair* path — the
battery-first path avoids it entirely by choosing a language the pinned
recognizer already reads.

## Confounders

- **Panel overlap with training data.** Two distinct overlaps must not be
  merged: (a) recognizer overlap — lv60/XLSR-53 was fine-tuned on Common
  Voice; whether G1/MLS panel recordings overlap its fine-tune set is
  unrecorded in Mac docs (NOT verified). (b) TTS-training overlap — parent
  pool rows trained the anchor; a battery on pool rows calibrates the
  recognizer honestly but says nothing about generated-audio transfer
  without leg 6 above. FR’s held-out-reader design avoids (b) by
  construction; EN/DE/IT/CS §31 panels were built eval-disjoint from their
  donors (§31 recipe), which mitigates text/speaker leakage for *model*
  evals but was never audited against the *recognizer’s* training set.
- **Synthetic-vs-real defect realism.** DROP_LAST cuts at forced-align phone
  starts inherit aligner error (the aligner uses the same lv60 posteriors
  the battery then scores — circularity flagged in D2B design confounders:
  "aligner circularity (use independent aligner for boundary audit)").
  Coarticulation ghosting at cut points and splice seams can make defects
  either easier (edge cues) or harder (ghost final phone) than real
  premature stops. TRUNC_ONLY_30’s easy AUC (0.999 PT) partly reflects cut
  abruptness; fade/silence-matched companions are the control, still unrun.
- **Dialect.** Proven binding in PT (pt-BR head → pt-PT battery: DROP_LAST1
  FC 0.827, `D2B_RECEIPT.md:72-76`). The same class of risk applies wherever
  the panel dialect differs from the recognizer fine-tune dialect — unmeasured
  for every candidate language; panel provenance (locale/accent metadata)
  must be recorded at assembly, per the CV-pt-PT procurement spec
  (`D2B_RECEIPT.md:59-62`).
- **Reduced finals.** The dominant PT failure. Analogues by language:
  FR nasal finals (86 % false-negative class in PT); DE final devoicing +
  unstressed finals (no validated voicing/length instrument,
  `docs/SUPERVISED_TRACK.md:1869-1872`); IT geminate/quantity finals
  (1-frame spans, UNAVAILABLE as localizer); ES lenited codas; EN unstressed
  final syllables and unreleased stops; CS ř/length (PARTIAL, unseen-speaker
  unverified). None of these has a measured DROP_LAST1 rate — that is
  precisely what the battery would measure, reported per final-phone class.
- **Canonical-target mismatch.** Battery references are canonical G2P IPA;
  real speakers reduce/delete canonical final phones (PT autopsy,
  `D2_RECEIPT.md:140-144`). A "false-complete" can be a speaker correctly
  producing a reduced final the reference over-specifies. Duration/class
  stratification (precondition 3) is the mitigation; a reference-side
  "realised-IPA" audit on a subsample is the stronger one (not yet built
  for any language).
- **Threshold inconsistency (floor 0.30 vs 0.40).** A language can be
  "calibrated" in retention readouts (≤ 0.40,
  `experiments/prosody/retention_curves.py:97`) while UNCALIBRATED under the
  §31 rule (> 0.30). Any battery pre-registration must fix one floor rule
  for panel admission and state it; do not inherit both.
- **Long-item prefix drift** is measurer-side, language-independent
  (28/185 PT): budget for length bins or a tail-window scoring variant;
  do not let pooled recall hide a long-bin collapse.
- **Bimodal real-speech posteriors.** PT complete-row `p_complete` quartiles
  [0, 0.187, 0.93, 0.994, 1.0] (`D2_RECEIPT.md:25-27`): a quarter of complete
  rows sit near zero. Expect the same shape elsewhere; per-class caps, not
  pooled-only gates, are the protection (Neon reconciliation, above).

## Ranked shortlist

Ranking criterion: probability that the *unchanged* lock (recall ≥ 0.90,
pooled FC ≤ 0.10, per-class caps) is satisfiable by the pinned lv60 `verify`
measurer, weighted by evidence already in hand. EN/DE/IT/CS/FR all start at
"battery never run"; the ranking is driven by (i) recognizer native-ness,
(ii) final-phone salience, (iii) panel existence/disjointness quality,
(iv) missing-calibration size. Cost driver in every row is panel + census +
splice build (CPU), not scoring (§Credible path cost paragraph), unless
noted.

| rank | language | instrument available now | missing calibration (before a lock attempt) | cost driver |
|---|---|---|---|---|
| 1 | EN | PER floor passes; `content_missing` + `first_phone_bad` validated (25 sent.); native lv60 language | map_phones census on a speaker-disjoint EN panel (expect ~clean); n≥200 battery with final-phone + length stratification; transfer audit (the `p_complete 0.38` generated item warns recall may bind) | Panel assembly + census (CPU); battery scoring ~10 min CPU |
| 2 | DE | PER floor passes (DE@500 PER 0.079); `content_missing` validated; ç identity quotable (span-level only) | Census; battery with final-devoicing stratum (weak-class risk, no voicing instrument); length stratum (no length instrument — report, don't gate) | Panel (MLS DE 100-row exists) + census; devoicing stratification design |
| 3 | IT | PER floor passes; `content_missing` + `first_phone_bad` validated | Census; battery with geminate/quantity-final stratum handled explicitly (1-frame spans known) | Census + final-class design; scoring CPU-minutes |
| 4 | ES | `content_missing` validated; PER floor 0.146 but n=16 only | Re-measure floor on n≥100 panel first (admission precondition); census; battery with lenition stratum; identity cells still uncalibrated (not needed for battery, needed for interpretation) | Floor re-measurement panel build (the only rank-ordered item needing new floor data) |
| 5 | CS | PER floor passes; `content_missing` validated | Census; battery; ř/length strata reported with unseen-speaker caveat (PARTIAL cells) | Census + panel; scoring CPU-minutes |
| 6 | FR | Best floor design (0.178, n=100, reader-disjoint); 20-row PROVISIONAL completeness calibration; `content_missing` validated | Full battery replacing the 20-row probe; nasal-final stratum is the expected binding class (PT analogue 86 % FN) — lock risk highest of ranks 1–6 despite best paperwork | Battery build only; **lock-failure risk** is the cost (nasal finals) |
| 7 | HI | None (floor > 0.30 UNCALIBRATED; no `content_missing`; aspiration 0/45) | Recognizer/floor repair (new instrument class) before any battery question; then census + battery | Recognizer work (GPU-h scale, D2B-like) — do not start as a battery |
| 8 | PT | Two measured LOCK_FAILEDs (lv60 + pt-BR head); PER floor valid 0.223–0.229 | Verified pt-PT corpus (CV pt-PT locale, CC0, accent metadata — procurement currently blocked, `D2B_RECEIPT.md:55-62`); then native-head retrain or lv60 re-battery with durations recorded | Corpus procurement + possible retrain (~2.65 GPU-h precedent) — gated OFF until data exists |

Recommendation: run the battery in **EN first** (cheapest census, native
recognizer, salient finals; a lock there validates the *construction* —
splices, stratification, transfer leg — before spending it on a harder
language), then DE/IT. Treat FR as the stress test, ES/CS as follow-ons once
their stratum caveats are priced in. Do not queue HI or PT batteries until
their recognizer/corpus preconditions exist; D3-oracle-style consumers must
stay gated OFF without a LOCKED battery (`reviews/20261223_night/D3_DESIGN_NOTE.md`,
lock precondition).

## NOT verified (explicit)

1. **Numeric per-language PER floors for cs/en/it/de** — asserted "passes"
   in Mac docs (§27 table, retention gates) but the values live in worker
   `recognition.json` / readout JSONs, which this Mac-local audit did not
   read. Only FR (0.178), ES (0.146, n=16), PT (0.223–0.229), SW (0.298),
   AR (0.265), TA (0.479, invalid) numeric floors were found in Mac text.
2. **HI numeric floor** — only the > 0.30 UNCALIBRATED verdict
   (`docs/SUPERVISED_TRACK.md:183`); no value in Mac docs.
3. **STIT `real23` registry contents** (`recogniser_registry_real23.json`,
   worker B): the validated-language lists are taken from
   `docs/STIT_CAPABILITY_MATRIX.md:58`; the registry file itself, its
   per-language recall/false-alarm numbers, and its panel provenance were
   not inspected (worker-only). `content_missing` recall/FC per language
   are therefore unquoted here — they may not exist.
4. **FR 20-row completion calibration internals** — panel manifest, rule
   definitions ("tolerant" vs "exact"), and per-class rates are not in Mac
   docs beyond the two summary sentences cited; the calibration could not
   be re-derived or audited from the checkout.
5. **lv60 inventory coverage (map_phones census) for en/de/it/es/cs/fr** —
   inferred from native-language status / validated content_missing;
   never measured. PT is the warning: one unmapped phone (U+028A U+0303,
   273 occurrences) killed 70 % of rows (`D2_RECEIPT.md:68-73`).
6. **Recognizer training-set overlap** with G1/MLS/panel recordings
   (Common Voice fine-tune of XLSR-53-espeak) — unrecorded in Mac docs;
   affects how honestly a pool-row battery certifies the recognizer.
7. **D2/D2B raw outputs** (`d2_calib_out.json`, `d2b_battery_out.json` on
   dgx1) — numbers taken from receipts; per-item rows, excised durations
   (v3 did not store them), and the 4493-candidate tau grid were not
   re-inspected. Receipt sha256 for D2B output is recorded in
   `D2B_RECEIPT.md:65-67` only.
8. **Whether `panel_test8` rows are speaker/text-disjoint from the G1
   training pool** — §31 panels are stated eval-disjoint from donors, and
   FR panels from training, but no Mac doc audits panel_test8 against
   `r9pool7s` rows; a battery built on panel_test8 must prove this first.
   (The panel file itself is not in this checkout — worker path only.)
9. **STIT pin `8b9631f` `ctc_tail.verify` source** — semantics taken from
   the D2 design note + RESEARCH_TOOLS; the pin tree was not imported in
   this audit (D2 note itself flags the same caveat for its worker smoke).
10. **Any completeness measurement on generated (TTS) audio beyond the
    single EN item** — including whether Mimi-codec artefacts shift
    `p_complete` systematically vs real speech. The transfer leg
    (precondition 6) is unbuilt for every language.
11. **Duplex-transfer relevance** (Pocket Duplex W236–W242 zero-shot
    verifier negatives, `FINDINGS.md` Pocket Duplex section): noted as
    convergent hypotheses (external zero-shot verifiers miss TRUNC1;
    supervised coverage features recover TRUNC2 but not TRUNC1) but not
    verified against UPB artifacts in this audit, per the duplex evidence
    interface in `AGENTS.md`.
12. **Cost figures** are anchored on the D2 design estimate (1–3 s/item)
    and D2B actuals; no timing was measured in this audit (Mac-local,
    read-only).

## Sources (exact)

- Batteries: `reviews/20261223_night/D2_RECEIPT.md`, `D2B_RECEIPT.md`,
  `D1_RECEIPT.md`, `D0_RECEIPT.md`, `D2_DESIGN_NOTE.md`,
  `D2B_DESIGN_NOTE.md`, `D3_DESIGN_NOTE.md`, `WORDS_COVERAGE_RECEIPT.md`;
  scripts `d2_calib_battery.py`, `d2b_calib_battery.py`.
- Floors/gates: `docs/SUPERVISED_TRACK.md` (§10 rule 4 :183; §11 :202-203,
  :223; FR floor :915; §31 :1856-1872; §39 PT :2014; pool composition :1288;
  §69–71c :3151-3325), `docs/REVIEW_STATUS.md:17`.
- STIT: `docs/PINS.md:14,21`; `docs/STIT_CAPABILITY_MATRIX.md:58,64-66,72-73`
  and §1–§3 rows cited inline; `docs/RESEARCH_TOOLS.md:1458,1505-1506`;
  `docs/ECOSYSTEM.md:33,42`; `docs/STANDALONE.md:18`.
- Completion calibration: `STATE.md:689-691,700,1146-1147`;
  `docs/PROSODY_AND_DURATION.md:29,86`; `FINDINGS.md:266-267,712-720`.
- Code: `experiments/nc1/paired_recognition.py:27-34,75-81`;
  `experiments/prosody/retention_curves.py:97,207`;
  `experiments/r9/next/identity_calib.py:32`;
  `experiments/r9/v2/independent_per.py`; `runtime/probe/kab_probe_score.py`.
- Neon reconciliation: `reviews/20261223_neon_night/RECONCILIATION_d2amend.md`.





