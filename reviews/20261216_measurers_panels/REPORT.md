# Trait measurers F8 — feasibility and panel construction: nasalization, quantity/gemination

Date: 2026-12-16. Scope: Neon Q7 order in `docs/SUPERVISED_TRACK.md` §27.1 F8
(nasalization first, quantity/gemination second, split vowel/consonant,
rate-normalised, phrase-position stratified, both gated through D1/F5), against
the gap analysis in `reviews/20261216_measurers/TRAIT_MEASURER_INVENTORY.md` §2–3.
Worker access was read-only plus small pure-CPU counting jobs through
`$STAGE/cpu.sh` on dgx/dgx2 (2026-12-16 ~07:30–08:35 UTC). No GPU job was queued,
no source was edited. Counts were produced by `count_panels.py` in this directory
(segmenting with the STIT pin `stit.phonetics.segment`, so token index `j` matches
`stit.ctc_tail.expected_phones`); raw count outputs are `counts_*.json` here.

Speaker halves below use the exact `identity_calib` rule
(`sha256("identity-calib:"+speaker) % 2`, `experiments/r9/next/identity_calib.py:63-64`),
requirement ≥20 tokens/class/speaker-half (`:32`, `:131-132`), gate AUC ≥0.90 /
balanced accuracy ≥0.85 (`:138`). Evidence is labelled MEASURED (counted or read
from source on a worker today) or HYPOTHESIS.

## Headline

- **Nasalization: BUILD FIRST.** Every French pair (ɑ̃|a, ɔ̃|ɔ, ɛ̃|ɛ, œ̃|œ) has
  1,300–19,900 eligible tokens per speaker-half in the MLS French pool — 65–1000×
  the ≥20 floor. The pinned recogniser's vocabulary contains all four nasal
  symbols and `stit.phonetics.representable("nasal_vowel", inventory)` is True
  (measured on dgx2); a 30-utterance CPU recogniser pass on the built panel
  emitted ɑ̃/ɔ̃/ɛ̃ frequently, but **œ̃ zero times** — œ̃ is the one risky cell.
  The `.90/.01` receipt behind the inventory's PARTIAL cell is **doc-only**
  (no JSON receipt exists in the STIT pin tree or this repo; different
  recogniser, speakers NOT VERIFIED). The one missing piece is a French
  neutral-alignment token exporter (new code, patterned on the Kabyle one);
  every downstream command already exists and is verified below.
- **Gemination: BUILD SECOND** (Italian first, Kabyle continuants second). Token
  counts are ample per consonant per half in both pools. The blocker is the span
  extractor: CTC spans collapse to one frame (MEASURED failure, inventory §1),
  MFA is not installed on either worker (measured empty), so the class-blind
  span must be an acoustic intervocalic-interval measurement — new DSP code,
  then calibration through the existing scalar-feature route.
- **Vowel length: DEFER.** No speaker-labelled Czech pool exists on either
  worker (G1 rows carry per-utterance pseudo-speakers; the v3a Czech rows are
  FLEURS ids), and the Beja panel's two speakers both hash to speaker-half 0, so
  `identity_calib`'s speaker-disjoint gate is degenerate there. Token counts are
  large but unusable for a speaker-disjoint claim. A donor pool with speaker ids
  (e.g. Common Voice Czech with client metadata recovered) is a prerequisite.

---

## 1. Nasalization (French-type vowels)

### 1.1 Panel source (exact paths, hashes measured on the workers today)

| item | worker path | SHA-256 / note |
|---|---|---|
| MLS-French source manifest (all-language v3a file, `mls_frv` rows = 4,832) | dgx2 `~/frankenstein-lab/phon/v3_060/v3a_train_ipa.jsonl` | `65cfaf4b1f247eaf76a89a49b183333af5129321534f10eb57092f81a227187b` (matches `fr_dose/REPORT.json` source hash) |
| same file on dgx | dgx `~/frankenstein-lab/phon/v3_060/` | **absent** (measured: no `*.jsonl` there) — asymmetry; audio `.flac` files themselves exist on both workers (verified 2/2 sampled paths) |
| French dose subsets (derived) | both `~/upb-runtime/exp/s1/fr_dose/{eval,R1,P1,R3,P3}.jsonl` | eval `4b1091ce9c6a207ea401e8301a197603b24247c763008e7aa66ae094522197b6` (identical on both workers); R3 `c9a10496…` (dgx) |
| MLS French audio | `~/frankenstein-lab/phon/mls_frv/audio/<reader>_<chapter>_<utt>.flac` both workers | reader id = first `_` field (the `build_dose.py` convention) |

Speaker ids: MLS reader ids (`fr-<reader>` in dose manifests; 138 readers in the
pool). IPA: frontend transcript with nasal vowels as base+combining tilde;
**the oral twin of ɑ̃ is written `a`, not `ɑ`, in this frontend** (measured:
oral `ɑ` never occurs as a segment in the pool). Pairs are therefore
ɑ̃\|a, ɔ̃\|ɔ, ɛ̃\|ɛ, œ̃\|œ.

### 1.2 Token counts vs the ≥20/class/speaker-half requirement

Eligible = within-word segment, twin not nasal-adjacent (previous/next segment is
not a nasal consonant m/n/ɲ/ŋ and not a nasal vowel) — the F8 guard, applied to
both classes (coda-insertion guard on the nasal side). Full output: `counts_fr.json`.

| pair | nasal half0 / half1 | oral half0 / half1 | nasal-adjacent excluded (nasal / oral) |
|---|---|---|---|
| ɑ̃\|a | 8,064 / 8,773 | 19,132 / 19,906 | 3,215 / 6,450 |
| ɔ̃\|ɔ | 4,645 / 4,652 | 2,363 / 2,403 | 1,522 / 3,626 |
| ɛ̃\|ɛ | 2,856 / 2,801 | 12,598 / 12,735 | 525 / 5,519 |
| œ̃\|œ | 1,337 / 1,420 | 1,318 / 1,310 | 22 / 215 |

74 speakers in half 0, 64 in half 1; 4,828 of 4,832 utterances carry ≥1 eligible
token. **Verdict: every cell clears ≥20 per half by 65× or more.** The
nasal-adjacent exclusion is the panel's main data cost (16% of ɑ̃, 25% of oral a)
and still leaves orders of magnitude of headroom.

**Panel built:** `panel_fr_nasal.jsonl` (this directory, SHA-256
`8a4c1ec7dce568ac99c271c22170d27dcf2dbf1569b95586657866e3f2f58823`) — 190
utterances, 87 speakers, ≤3 utterances/speaker, deterministic filename-hash
order, the 100 `fr_dose` eval utterances excluded (so the calibration panel stays
disjoint from the French evaluation panel). Per-cell panel tokens ≥60 everywhere
(hardest: oral œ 60/60, nasal œ 63/65). Rows carry `filename, audio (worker
absolute path), ipa, language, speaker, half, duration, words (word timings from
v3a), tokens[{j, seg, kind, key}]`. No audio was copied.

### 1.3 Recogniser representability — the `.90/.01` cell and what the pinned recogniser actually does

- The inventory's PARTIAL `.90/.01` French-nasal cell traces to exactly one
  place: STIT pin `docs/research/phonetic-roundtrip.md` §6 (worker path
  `~/upb-runtime/stit/current/docs/research/phonetic-roundtrip.md`, line 149:
  "French nasal vowels (.90 / .01)" under USABLE). Measured limits of that cell:
  recogniser is **`facebook/wav2vec2-lv-60-espeak-cv-ft`** (not the pinned
  xlsr-53), 16 utterances/language, **speaker identities unavailable —
  unseen-speaker NOT VERIFIED throughout** (§6 preamble), pooled over all nasal
  vowels (no per-vowel split), and **doc-only**: a grep of the whole STIT pin
  tree (8b9631f) finds no JSON receipt for it (`nasal` occurs only in an
  unrelated orthography case), and none exists in this repo. It is a prior,
  not a calibration.
- Pinned recogniser (UPB pin: xlsr-53 @ `2c73378`, `docs/PINS.md`): vocabulary
  **contains** `ɑ̃ ɔ̃ ɛ̃ œ̃` (measured in its `vocab.json` on dgx2), and
  `stit.phonetics.representable("nasal_vowel", inv)` returns **True** (measured
  via `cpu.sh` on dgx2 against the pin at `8b9631f3df872982909d914f60b2b949442844ff`).
- Emission in practice (MEASURED today): STIT pin `phone_recognizer_runner.py`
  (verified `--help` on dgx2) run through `cpu.sh` on the first 30 panel
  utterances (`fr_rec30.jsonl` here, SHA-256 `f12582d0…`). Expected tokens in
  those 30: ɑ̃ 110, ɔ̃ 63, ɛ̃ 34, œ̃ 20. Greedy emissions: **ɑ̃ 155, ɔ̃ 67, ɛ̃ 33,
  œ̃ 0**; oral `a` 301, `ɑ` 0, `ɔ` 41, `ɛ` 189, `œ` 11. So the pinned recogniser
  does emit three of the four nasal vowels on real French speech at roughly the
  expected rates (utterance-level presence, not token accuracy — no alignment
  was scored), and **œ̃ was never emitted in 30 utterances despite 20 expected
  tokens**. Per-vowel calibration must therefore treat œ̃ as at-risk: expect
  `not_tested` or `rejected` for œ̃\|œ with the posterior route, and do not let
  the pooled cell hide it (`identity_calib` reports per-pair cells for exactly
  this reason — a pair below 20 in the report half is listed `not_tested`).

### 1.4 Cheapest concrete calibration recipe

Posterior route (inventory §3: "posterior recipe if representable" — it is, for
three of four vowels). One new adapter is unavoidable; everything after it exists.

1. **French token exporter — NEW CODE (the blocker).** Adapt the Kabyle pattern
   (`runtime/probe/kab_probe_score.py` `--tokens-out`, usage at its line 21–22;
   neutral groups in `runtime/probe/kab_probe.py:47-56`, currently Kabyle pairs
   only): neutral alignment maps both members of each pair to one recogniser
   token for *timing only* (ɑ̃→a, ɔ̃→ɔ, ɛ̃→ɛ, œ̃→œ), so token position cannot
   depend on the label under test; output the same file/spans/token JSONL the
   Kabyle exporter emits for `panel_fr_nasal.jsonl` rows. (The STIT generic
   `hidden_state_probe_runner.py` was checked: it aligns with the *expected*
   phones via `map_phones` and has no neutral option — usable as the §1.5
   fallback, not as the primary, because its timing is label-induced.)
2. **Posterior extraction — existing, verified usage**
   (`experiments/r9/next/identity_extract.py:12`):
   `$STAGE/cpu.sh experiments/r9/next/identity_extract.py TOKENS.jsonl AUDIO_ROOT REAL.jsonl --condition original`
   (CPU recogniser pass; AUDIO_ROOT must resolve the panel's French `.flac`
   paths — a symlink root on the worker, as was done for Kabyle).
3. **Calibration — existing, verified** (usage printed by the tool itself on
   dgx2 today; deployed copy `~/upb/experiments/r9/next/identity_calib.py`,
   SHA-256 `4a9628a7…b2eb2`):
   ```
   $STAGE/cpu.sh experiments/r9/next/identity_calib.py calibrate CAL.json fr_nasal \
     ɑ̃,ɔ̃,ɛ̃,œ̃ a,ɑ,ɔ,ɛ,œ ɑ̃,ɔ̃,ɛ̃,œ̃ a,ɔ,ɛ,œ panel_fr_nasal.jsonl REAL_EXTRACT.jsonl --one-vs-rest
   ```
   One-vs-rest is mandatory (a two-class ɑ̃-vs-a ratio cannot see a third sound);
   per-vowel pairs are read position-wise by the tool itself. Run **per-vowel
   cells as separate calibrations as well** (ɑ̃|a alone, etc.) so a failing œ̃
   cannot hide inside a pooled pass.
   Stricter standard (STIT pin): `stit.identity.calibrate` (pin
   `src/stit/identity.py:138+`) additionally requires negative-control classes
   at FA ≤0.05 and refuses pair-mode validation. Its token schema
   `{target, speaker, op, decoded, posterior, floor}` is a pure reshape of the
   `identity_extract` output (`sym/max_post/max_post_floor/decode_op/decode_symbol`
   are already computed there) — fold the reshape into step 1's exporter, with
   controls = other oral vowels (i, u, y) and nasal consonants (m, n). Either
   tool must pass; report both statuses.
4. **Codec gate (F5/D1) — existing, verified commands**
   (`experiments/prosody/codec_ceiling.py` docstring steps 1–3; worker copy
   SHA-256 `68597509…` on dgx2): roundtrip the panel, re-extract, re-calibrate,
   `--compare … --auc-tolerance 0.05`. Tiers per §27.1 F5: QUOTABLE /
   CODEC_CALIBRATED / CODEC_FRAGILE.
5. **Apply to generated audio:** `identity_calib.py apply …` (same verified
   usage block) on French-arm generations, reporting per-token judged-positive
   **with alignment coverage**, plus the coda-insertion guard: tokens whose
   following decoded segment is a nasal consonant are counted separately as
   ambiguous ([Ṽn] realisations), never silently as nasal hits.

### 1.5 Fallback if the posterior route fails on a vowel

Hidden-state pair probe through the STIT pin runner (generic `--pairs`,
verified `--help` on dgx2):
`cpu.sh …/examples/runners/hidden_state_probe_runner.py --manifest panel_fr_nasal.jsonl --model-dir <xlsr-53 snapshot> --probe-dir DIR --out TOKENS.jsonl --pairs "ɑ̃:a,ɔ̃:ɔ,ɛ̃:ɛ,œ̃:œ"`,
then `stit contrast-validate`. Caveat (source-stated): timing comes from the
expected phones, so this path carries the label-induced-timing bias the Kabyle
neutral alignment was built to remove — acceptable as a marking leg only
alongside a posterior identity leg, not alone.

### 1.6 Gates and blockers (nasalization)

- **F5:** AUC ≥0.90, BA ≥0.85, target recall ≥0.80, twin FA ≤0.15 (ΔFA ≤+0.05),
  ΔAUC ≥−0.05 codec vs real, alignment coverage ≥95%. Per-vowel cells, not pooled only.
- **F8:** oral twins exclude nasal-adjacent contexts (done in the panel);
  coda-insertion guard in apply (step 5). No PER-only or marking-only claim.
- **Blockers:** (i) new French exporter (step 1) — the only new code, needs
  review like any trainer-adjacent measurement change; (ii) œ̃ emission risk
  (measured 0/30 utterances); (iii) v3a source manifest exists only on dgx2
  (panel audio paths resolve on both, but a rebuild on dgx needs the source
  copied or the panel manifest in this directory used as the record);
  (iv) frontend spelling: pairs must be written ɑ̃\|a etc. in every tool
  invocation, or counts silently read zero for oral ɑ.

---

## 2. Quantity — vowel length and consonant gemination (split, per F8)

### 2.1 Annotation durations: what actually exists

| pool | timing annotation | speaker ids |
|---|---|---|
| MLS Italian (v3a `mls_itv`, 5,233 utts) | **word** start/end per row ✓ (`counts_it` source); phone-level ✗ | reader ✓ (65) |
| G1 pool Italian (r9pool7s, 2,000 rows) | none | mixed: 1,208 MLS rows `it-<reader>` ✓, 792 CV rows `it-utt-<id>` ✗ (measured) |
| Kabyle realign train (2,296 kab rows, 139 speakers; build_audit SHA `fdc4e27b…`) | utterance duration only | hashed CV speaker ✓ |
| Czech G1 pool (1,991 rows) / v3a FLEURS cs (7,970 rows) | v3a: word timings ✓; G1: none | **none usable** (per-utterance pseudo-ids / FLEURS ids) |
| Beja DoReCo (`run/beja/{train,eval}.jsonl`, dgx) | eval rows carry a phone list + total `real_duration_s`, **no per-phone durations in the worker copy**; the original `metadata_fullphones.jsonl` was not found under `~/fable-upb-staging`/`~/frankenstein-lab` (depth-4 search) | 2 speakers ✓ (`beja1238_AA/ZH`) |

No pool on either worker has phone-level durations for Italian/Kabyle/Czech.
Word timings (Italian/Czech v3a) are enough for rate normalisation covariates,
not for phone spans.

### 2.2 Token counts

**Consonant gemination, intervocalic within-word (primary stratum), per consonant and half** — full tables in `counts_it.json` / `counts_kab.json`. Headline cells:

- Italian (MLS, 65 readers, halves 28/37): geminates kː 1196/1473, tː 2709/3369,
  pː 446/464, bː 289/467, dː 106/117, tsː 458/529, tʃː 584/719, dʒː 396/558,
  fː 293/311, vː 136/213, sː 1911/2776, lː 3688/4250, mː 316/510, nː 722/913,
  ɲː 441/513, with singleton twins of the same order (e.g. single t 4503/6105).
  Measured notation facts: intervocalic singleton s is written **z** (single s
  8/7), and geminate r/z cells are **absent** in this frontend's spelling — those
  consonants cannot form cells from this pool as transcribed.
- Kabyle (139 speakers, halves 70/69): geminates kː 124/91, qː 63/51, χː 43/47,
  tˤː 30/31, sː 66/66, lː 117/95, mː 79/59, nː 62/48, rː 58/48, dː 91/68,
  bː 38/20. **Singleton stops intervocalically are absent** (measured: no
  single-k/t/b/d/g/p intervocalic tokens) because the transcription writes them
  spirantised (θ x ç ð β ɣ) — Kabyle stop-geminate cells need a different
  context (post-nasal/word-initial strata) or an explicitly spirant twin, which
  is a manner confound to state, not hide. Continuants (l m n r s f) and q have
  clean same-manner twins ≥20/half.

**Vowel length:**
- Czech (G1 pool): long a 2043, e 1314, i 4100, o 56, u 715; short a 6530,
  e 8863, i 6301, o 8039, u 2416. Counts fine; **speakers absent** → no
  speaker-disjoint calibration possible from this pool (see headline).
- Beja: long a 382, e 352, i 298, o 215, u 98; short a 1028, i 668, e 121,
  o 50, u 25 — **both speakers hash to half 0** (measured), so
  `identity_calib`'s fit half is empty by construction (`not_tested`). A
  leave-one-speaker-out variant would be new methodology, not the existing gate.

**Panels built:** `panel_it_gem.jsonl` (SHA-256 `f8919330…`, 195 utts, all 65
readers at the 3-utt cap, pooled geminates 490/555 per half; per-consonant cells
≥20/half for k, t, s, l, n, tʃ — b/p/d/f/m/ɲ sit at 7–29 and need the cap raised
before they are treated as cells) and `panel_kab_gem.jsonl` (SHA-256
`0ceae8ad…`, 412 utts, 139 speakers, pooled geminates 201/164 per half —
cap-limited subsample; the pool counts above are the feasibility numbers).
Rows carry word timings for Italian (rate covariates), utterance duration only
for Kabyle.

### 2.3 Class-blind span options — assessment against the known failure

MEASURED failure to beat (inventory §1, `STIT_CAPABILITY_MATRIX.md:51,63`):
Italian CTC spans collapsed to one frame (B08: all spans 1 frame); the Luganda
gemination cue validated at .90 with its own labels fell to **.57 class-blind**.
STIT pin guards encode exactly this (`contrast.py:136-140` segcheck:
a segmenter that distinguishes the pair members invalidates the cell;
`ctc_tail` collapsed phones — position only, never contrast).

| option | class-blind? | status |
|---|---|---|
| CTC Viterbi span duration | timing from expected label | **UNAVAILABLE** — measured 1-frame collapse |
| Recogniser posterior margin (ː vs plain) | window posterior, no span | measured weak where tried: Beja C13 AUC .718 (below the .90 gate); Italian length recall .10 (roundtrip §6, UNRELIABLE). A re-gated candidate only, expectation low |
| Allosaurus segment durations | recogniser segments | UNAVAILABLE — measured AUC .523, fixed ~45 ms segments (matrix:50) |
| **Acoustic intervocalic interval** (energy/spectral-nucleus boundaries between the flanking vowels; closure span for stops, frication/sonorant span between vowel nuclei for continuants) | boundaries from waveform only; label selects the slot | **recommended** — new DSP extractor; STIT pin already ships level/speech-bounds primitives to build on; stops are the easy stratum, continuants harder (state per-manner accuracy) |
| MFA forced alignment with length-neutralised dictionary (tː→t, aː→a) | acoustic HMM spans, pair-blind dictionary | viable but MFA is **not installed** on either worker (measured: `which mfa` empty, venv pip list has no montreal/praat) — an install + licence/env decision, not a quick script |
| Hidden-state probe at centre frame | label-aligned timing | HYPOTHESIS only; a centre-frame probe has no access to span duration — weak prior, do not spend the first build here |

Rate normalisation (F8): per-token duration ÷ local rate. Italian panel rows
carry v3a word timings → local phones/sec around the token; Kabyle rows carry
utterance duration only → duration ÷ utterance phones/sec, coarser (CV utterance
lengths vary; per-speaker median normalisation is the fallback and must be
stated). Phrase position: the panel stratum is word-internal intervocalic only,
which removes utterance-final lengthening and initial strengthening by
construction; word position (initial/medial/final syllable) should still be
reported as a stratum, per F8.

### 2.4 Calibration route and a tooling trap

Duration-ratio scalar → calibration. Two existing routes, one trap:

- UPB `identity_calib --feature NAME` (verified: `:21-22`, scalar field of token
  rows) — **but its `sym()` strips `ː` (`:35-36`)**, so geminate `tː` and
  singleton `t` collapse to the same class key and no quantity cell can be
  calibrated from raw IPA symbols. First build must either write distinct
  placeholder symbols in the extractor output (e.g. `tL` vs `t`; workable today,
  ugly) or carry a small reviewed patch to `sym()`/seeding with regression
  tests for the Kabyle cells that depend on the stripping.
- STIT pin `contrast.validate` (signature verified in pin source
  `src/stit/contrast.py:128-135`): tokens `{cls: marked|plain, value, speaker,
  word, context, item}`, word-bootstrap AUC-low ≥0.75, permutation null,
  unseen-word BACC ≥0.7, plus the segcheck pair-blindness guard. This is the
  STIT-native route for a scalar duration cue and avoids the `ː`-strip trap —
  **recommended primary for gemination**, with `identity_calib --feature`
  (placeholder symbols) as the cross-check. STIT pin `identity.py` has no
  acoustic-feature mode (verified by grep: posterior-only), so it is not the
  quantity tool.

Per-consonant cells (kː|k, tː|t, pː|p … separately; pooled-gemination duration
is not a phonetic claim, since base durations differ by manner). Codec gate F5
applies unchanged (duration ratios through Mimi roundtrip, Real→Codec tiers);
word timings let the codec pass reuse the same panel rows.

### 2.5 Gates and blockers (quantity)

- **F5** as §1.6, per consonant (gemination) / per vowel quality (length).
- **F8:** vowel/consonant split ✓; rate-normalised ✓ (word-timing covariate,
  Italian; utterance-rate proxy stated for Kabyle); phrase-position stratified
  ✓ (intervocalic stratum; report word-position strata).
- **Blockers:** (i) class-blind span extractor is new DSP code (the build);
  (ii) MFA absent — only needed if the acoustic route fails on continuants;
  (iii) `identity_calib` ː-stripping (above); (iv) Kabyle stop twins absent
  intervocalically (spirantised spelling) — context redesign or continuant/q
  cells only; (v) vowel length: no speaker-labelled donor pool (Czech) and
  Beja's degenerate hash split — **defer vowel length until a speaker-id pool
  is secured**; (vi) Italian geminate r/z and singleton-s notation gaps in this
  frontend's spelling (cells impossible as transcribed).

---

## 3. Ranked recommendation

1. **Nasalization posterior calibration (build first).** Panel ready
   (`panel_fr_nasal.jsonl`, every per-vowel cell ≥60/half in-panel, ≥1,300/half
   in-pool), representability measured True for the pinned recogniser, emission
   measured for ɑ̃/ɔ̃/ɛ̃. Cost: one reviewed exporter adaptation (neutral
   alignment, ~the Kabyle pattern) + CPU extraction on 190 utterances + codec
   pass. Expected outcome: ɑ̃/ɔ̃/ɛ̃ cells quotable or codec-calibrated; œ̃ likely
   `not_tested`/`rejected` — report it, don't pool it away.
2. **Italian gemination duration cue (build second).** Panel ready; counts per
   consonant ≫20/half for all major consonants. Cost: new class-blind acoustic
   span extractor + `contrast.validate` cells per consonant, stops first
   (closure spans are the most verbatim acoustic interval), continuants after.
   Reuses the token/window infrastructure discipline from (1) but not its code.
3. **Kabyle gemination (third, same extractor).** Continuant/q cells from the
   existing panel; stop cells only after a context redesign (post-nasal/initial
   strata) is pre-registered. Rate normalisation is coarser (no word timings).
4. **Vowel length: defer** until a speaker-labelled donor pool exists on a
   worker. Do not build on Czech pseudo-speakers or Beja's 2-speaker hash split;
   either would produce a number that looks calibrated and is not.

## What was NOT verified

- No calibration was run: the French exporter does not exist yet, so no
  `identity_calib`/`stit.identity` cell, AUC, or codec (F5) result exists for
  either trait. The 30-utterance recogniser pass measured *emission presence*
  only (no token alignment scored, no posteriors read).
- The acoustic span extractor for gemination was assessed from source/receipts,
  not prototyped; continuant-span accuracy (l/m/n between vowel nuclei) is
  unmeasured.
- Panel audio was not copied or auditioned; file existence was verified by
  path on the workers for sampled rows, and the counting script did not open
  audio. The dgx2-only presence of the v3a source manifest (dgx has the audio
  and the derived dose subsets but not the source JSONL) is recorded above as
  an asymmetry, not repaired.
- MFA absence was checked by `which mfa` and the venv-v2 pip list on dgx
  (and `which` on dgx2); a system-wide install elsewhere on the machines was
  not exhaustively searched.

---

## 4. French nasal posterior calibration, Real→Real (2026-12-16, dgx2 CPU) — added later same day

This section supersedes the first bullet of "What was NOT verified" above
(which was accurate when written): the exporter in §1.4 step 1 now exists and
the Real→Real calibration chain has been run once, on dgx2, CPU only through
`$UPB_STAGE/cpu.sh`. No GPU job was queued. Results are **PROVISIONAL** until
the exporter has the independent review any new measurement component needs
(`docs/REVIEW_POLICY.md`); nothing here is a codec (F5) tier yet.

### 4.1 Exporter: `experiments/prosody/fr_nasal_export.py`

- Design (docstring in the file): emits the `kab_probe_score.py --tokens-out`
  three-record schema (`rec` = file/spans/token) consumed unchanged by
  `identity_extract.py`, rather than duplicating that tool's recogniser pass
  and window logic. Neutral timing: nasal vowel and oral twin map to the
  SAME recogniser id (ɑ̃→a, ɔ̃→ɔ, ɛ̃→ɛ, œ̃→œ) for the Viterbi alignment, so
  token position cannot depend on the label under test. Two forced
  adaptations, both documented in the file: the file record's `phones` is
  the pre-neutralised sequence (the deployed Kabyle `to_ids(neutral=True)`
  in `identity_extract.py` knows only Kabyle pairs, so pre-neutralised
  phones keep its decode reference label-independent too), while the true
  segment is preserved in each token's `sym`/`seg`/`kind`/`key`/`pair` for
  `identity_calib`. A token is located iff the neutral Viterbi path assigns
  it ≥1 frame; unlocated tokens are emitted flagged `unlocated` with no
  span (hence no posterior reading downstream) and counted in the summary.
  Never scored from panel ground-truth alignment: panel `tokens` supply
  only the eligible (j, seg) selection, validated against a fresh STIT-pin
  re-segmentation (mismatch/out-of-range tokens excluded and counted); if a
  row has no panel tokens, eligibility is recomputed with the panel
  builder's nasal-adjacency guard.
- Pure tests: `tests/test_fr_nasal_export.py`, 11 passed locally
  (`python3 -m pytest -q tests/test_fr_nasal_export.py`) — neutral-id
  label independence, fail-closed unmapped phones, affricate/length
  handling, panel-token validation, nasal-adjacency exclusion, schema.
- Deployment evidence (dgx2 `~/upb`, hashes measured after `scp`, no git pull):
  exporter SHA-256 `8a7ccc22…5adff` (identical local and on dgx2);
  `identity_extract.py` `887bd8c1…20609` and `identity_calib.py`
  `4a9628a7…2eb2` on dgx2 identical to this checkout; deployed
  `kab_probe.py` `e121f233…c04068` identical to `runtime/probe/kab_probe.py`.
  Recogniser: pinned xlsr-53 snapshot `2c733782…` under
  `~/upb-remote-evacuation-20261129/…/snapshots/` (vocab SHA-256
  `d732ab24…508d7d0`; all four nasal and oral symbols present at the panel's
  codepoints). STIT pin imported from `~/upb-runtime/stit/8b9631f/src`
  (module path recorded in the export summary). Panel copy on the worker
  hashes to `8a4c1ec7…58823`, the value recorded in §1.2.
- Run (worker work dir `~/upb-runtime/exp/fr_nasal_20261216/`; tokens and
  extract kept there, calibration JSONs copied back to `nasal_calib/` here):
  smoke first (3 utts: 60/60 located; `identity_extract` smoke read nasal
  posteriors), then full panel — **190/190 files ok, 4299/4299 selected
  tokens located, 0 segmentation problems** (`export_summary.json` in
  `nasal_calib/`). `identity_extract --condition original` with
  AUDIO_ROOT `~/frankenstein-lab/phon/mls_frv/audio`: 190 files, 4299
  tokens, 0 missing audio, 4299/4299 rows with `max_post` (verified).

### 4.2 Calibration results (`identity_calib calibrate --one-vs-rest`)

Commands per §1.4 step 3, one per vowel plus pooled; speaker halves are the
tool's sha256 rule (fit = half 0, report = half 1; verified against the
panel's `half` field, 0 mismatches) and **every fit/report count below
matches the panel counts of §1.2 exactly**, with 0 tokens lacking a speaker.
Gates: AUC ≥0.90, balanced accuracy ≥0.85, ≥20 tokens/class/half (all cells
≥60/half). Recall = `positive_judged_positive`, twin FA = 1 −
`negative_judged_negative` (report half).

| cell | fit pos/neg | report pos/neg | AUC | BA | recall | twin FA | status |
|---|---|---|---|---|---|---|---|
| ɑ̃\|a | 330 / 721 | 359 / 827 | 0.9880 | 0.9739 | 0.9526 | 0.0048 | **validated** |
| ɔ̃\|ɔ | 185 / 87 | 166 / 101 | 0.9959 | 0.9740 | 0.9578 | 0.0099 | **validated** |
| ɛ̃\|ɛ | 129 / 491 | 108 / 547 | 0.9600 | 0.9483 | 0.9167 | 0.0201 | **validated** |
| œ̃\|œ | 63 / 60 | 65 / 60 | 0.7087 | 0.7404 | 0.6308 | 0.1500 | **rejected** |
| pooled (all 4) | 707 / 1359 | 698 / 1535 | 0.9819 | 0.9573 | 0.9341 | 0.0195 | **rejected** (tool verdict: its œ̃\|œ pair cell, AUC 0.8423 / BA 0.6987, fails) |

Calibration JSONs: `nasal_calib/calib_{atilde,otilde,etilde,oetilde,pooled}.json`
(local SHA-256 `678249a4…`, `22be5e02…`, `4303b072…`, `bdeee775…`, `3ba5be85…`).
Thresholds (fit half): ɑ̃ −2.783, ɔ̃ −2.046, ɛ̃ −4.504, œ̃ −2.904 log units.

Reading, honestly:

- **ɑ̃|a, ɔ̃|ɔ, ɛ̃|ɛ validate on real speech** with margin on every gate
  (recall 0.92–0.96 ≥0.80, twin FA 0.005–0.020 ≤0.15).
- **œ̃|œ is rejected on the dedicated cell** (AUC 0.709, BA 0.740, recall
  0.631) — consistent with §1.3's zero greedy emissions: window-max
  posterior still finds sub-threshold œ̃ mass on 63% of tokens, but not
  enough to separate from oral œ. The smallest counts in the panel
  (60 oral œ/half) may add threshold-fit noise, but AUC 0.71 is far below
  the 0.90 gate; token volume alone is not a plausible fix. The pooled run
  does **not** rescue it: its headline passes, the tool still returns
  `rejected`, and under the pooled threshold 43% of oral œ tokens are
  judged positive. Quote per-vowel cells only.
- A first œ̃ attempt was mis-specified by an operator typo (positive
  symbol literally "œuvre", 0 positive tokens, `not_tested`); that file was
  moved aside on the worker
  (`…/fr_nasal_20261216/calib_oetilde_WRONGARG_oeuvre.json.aside`), not
  deleted and not used. The rerun built œ̃ by codepoint
  ([0x153, 0x303], verified before the call); the table above is the rerun.

### 4.3 Blockers for F5 codec tiers (next step, not run here)

1. **Codec roundtrip needs a GPU queue entry.** `codec_ceiling.py` step 1
   is documented with `--device cuda` (Mimi encode/decode); nothing was
   queued in this CPU-only task. Its inputs from `config/local.env`:
   `--model-dir $UPB_FOUNDATION --pocket-root $UPB_POCKET_ROOT
   --phoneme-root $UPB_PHONEME_ROOT` on dgx2.
2. **Only validated real cells can receive a codec tier.**
   `codec_ceiling.py` returns INCONCLUSIVE for a non-validated real
   calibration, so ɑ̃|a, ɔ̃|ɔ, ɛ̃|ɛ can proceed to the ΔAUC ≤0.05 compare,
   while **œ̃|œ has no Real→Real validation and therefore no F5 tier is
   claimable for it** on this route. Options for œ̃ (separate, pre-registered
   work): the §1.5 hidden-state fallback (with its label-induced-timing
   caveat), a different recogniser, or explicit `not_tested` reporting.
3. **Condition routing for the codec extract.** This exporter sets
   `role=reference`, and `identity_calib` admits rows with condition
   `original` **or** role `reference`; real and codec extracts must stay in
   separate files (as `codec_ceiling.py` step 2 does) — merging them would
   silently pool conditions. The exporter itself is reusable on the
   roundtripped manifest verbatim (it reads `filename`/`ipa`/`audio`; the
   roundtrip manifest preserves the first two and rewrites `audio`), with
   `identity_extract` AUDIO_ROOT pointed at the roundtripped wav directory.
   Roundtrip durations may shift spans; exporter coverage on codec audio
   must be re-reported, not assumed at 4299/4299.
4. **Independent review of the exporter is still owed** before these cells
   are authoritative rather than provisional; a reviewer should check in
   particular the pre-neutralised `phones` adaptation and the
   located-token criterion against `identity_extract`'s window code.
5. **Not run:** the stricter STIT-pin `stit.identity.calibrate` route
   (negative controls at FA ≤0.05) from §1.4 step 3 — either tool passing
   was the stated standard, and only `identity_calib` was run; the
   coda-insertion guard at apply time on generated audio (§1.4 step 5);
   any generated-audio scoring. Alignment coverage on real speech is
   4299/4299 (≥95% F8 requirement met for Real→Real only).

## 5. Italian stop gemination interval extractor + calibration (2026-12-16, dgx2 CPU) — added later same day

Tool: `experiments/prosody/gem_interval.py` (pure tests
`tests/test_gem_interval.py`, 10 passed locally). It locates each within-word
intervocalic stop interval (closure+burst) from waveform energy alone —
proportional phone zones only place the flanking-vowel search windows; the
span itself never receives the singleton/geminate label (label-swap mutation
tested). Primary feature fixed before calibration: `rate_norm` = interval
seconds × word phones/sec. Panel: `panel_it_gem.jsonl` on dgx2
(`/home/gabriele/upb-runtime/exp/panel_it_gem.jsonl`, 195 rows → 143 unique
utterances, 663 planned tokens). Coverage: files_ok 139/143; measured tokens
p 61/63? (see summary), t 403/445, k 118/135 planned measured-or-abstained
with abstentions counted per class (no_interval/no_flanking_vowel_peak/
out_of_range): measured p 61/71, t 403/457, k 118/135 planned. Artifacts: `gem_calib/{tokens_final.jsonl,summary_final.json,
contrast_validate.json,calib_{p,t,k}.json}`. **PROVISIONAL:** the boundary
rule was settled on this panel's worst-case waveforms, so a held-out panel
and independent review are required before any cell is authoritative.

STIT `contrast.validate` (pin) on `rate_norm`, per consonant: **t validated**
(real AUC 0.880 [0.841,0.915], 140 marked/263 plain, wrong-label null pass,
unseen-word worse BAcc 0.738 pass); **p rejected** (real AUC 0.894 pass but
wrong-label permutation null failed — context confound not excluded;
identity_calib `not_tested`: only 11/11 positive tokens per half);
**k rejected** (AUC 0.862, unseen-word BAcc 0.679 < 0.70).
identity_calib --feature cross-check (speaker-disjoint halves):
t AUC 0.9009 BA 0.8252 **rejected** (below 0.90/0.85 pair gate on BA);
k AUC 0.8216 BA 0.7787 rejected; p not_tested (<20/half).
So today: one contrast-validated marking cell (t, STIT route), **no joint
speaker-disjoint cell at the F8 gate for any consonant**, and no codec (F5)
tier. Next: held-out panel + p/k span refinement; vowel length stays deferred
(no speaker-labelled pool).

**Held-out readout (2026-12-16, utterance-disjoint; speaker-disjoint proved
impossible — the panel covers 5016/5233 candidate rows' speakers, i.e. ~all
MLS-it readers).** 252 unseen utterances (65 speakers, speakers seen in
panel), frozen panel thresholds applied: t AUC **0.887** (263 gem/442 single,
BA 0.809 — close to panel 0.880/BA-at-threshold, no collapse),
p AUC 0.830 (37/82, BA 0.769), k AUC 0.809 (94/85, BA 0.726). The interval
feature generalises across utterances at panel level; the p/k rejections and
t's BA-gate failure stand. A speaker-disjoint test needs a second corpus
(FLEURS-it has no word timings — extractor adaptation required).
