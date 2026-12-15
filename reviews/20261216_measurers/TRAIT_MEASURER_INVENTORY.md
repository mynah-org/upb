# Trait-general phonetic measurer inventory — 2026-12-16

Analysis only. No code was changed, no worker or network access was used.
Every row is labelled **MEASURED** (present in code or a receipt cited) or
**HYPOTHESIS** (my inference, chiefly in §3). File:line citations refer to
this checkout; STIT citations refer to the pinned commit `8b9631f`
(`git -C mynah-stit show 8b9631f:src/stit/<file>`).

**Definition used throughout.** A *calibrated joint measurer* for a trait
must, on real speech, pass a speaker-disjoint gate (threshold fitted on one
speaker half, rates read on the other; `MIN_PER_HALF=20`, AUC ≥ 0.90,
balanced accuracy ≥ 0.85 — `experiments/r9/next/identity_calib.py:32`,
`experiments/r9/next/voicing.py:17-19`) for **both** legs on the same token:
(1) marking — the token carries the trait rather than its plain twin, with
twin false-alarm control; and (2) base identity — the token is still the
expected base consonant/segment, not a third sound or a deletion
(`experiments/r9/next/identity.py:19-25` states exactly this two-leg
contract; STIT's pin version adds mandatory negative-control classes, a
false-alarm ceiling of 0.05 per control class, and refuses ever to validate
pair-mode as identity — `src/stit/identity.py:35`, `:152-161`, `:254-266`
at the pin). A validated marking probe alone, a recogniser decode alone, or
PER alone does not meet this definition (§4).

## Headline gap (one paragraph)

**MEASURED.** Exactly one trait/host family comes close to a calibrated
joint measurer today: pharyngealisation on sibilant hosts (`zˤ`, `sˤ`),
where a validated Kabyle L12 marking probe (`docs/STIT_CAPABILITY_MATRIX.md:25`)
and a validated one-vs-rest posterior identity rule
(`reviews/20261212_nc1/calib2/z_rest.json`: AUC 0.9952, BA 0.9699; pairs
`z|s` 0.9978/0.9849, `zˤ|sˤ` 0.9994/0.9730) are intersected per token —
and even there the joint object is two separately calibrated legs, the
identity leg carries the stated limit "real recordings only (no codec
condition)" (`identity_calib.py:129`), the stricter window+decode rule in
`identity.py` has no validated receipt and its four-cell table refuses to
run without an as-if-target-aligned calibration (`identity.py:186-187`),
and no STIT-pin `stit.identity` cell with negative controls exists in this
repo for any trait. Every other trait UPB needs next — clicks, ejectives,
implosives, aspiration, nasalisation as a modification, stop voicing as a
joint claim, tone, vowel/consonant quantity, palatalisation, labialisation,
breathy phonation, retroflex nasals — has encoder support and (in STIT) a
*label predicate*, but no calibrated joint measurer: at best a
marking-only validated probe (retroflex stops/liquids, uvular place),
a PARTIAL real-speech cell below the joint gate, a REJECTED acoustic cue,
or nothing.

## 1. Trait table

Encoder support = `phonetics_v2.py` tables (spacing modifiers `:27-41`,
combining `:43-72`, bases incl. clicks/implosives `:132-136`) and
`schema_v3.py` (modifier lane `:42-43`, quantity modifiers `:63`, tone
lane `:44`, language profiles `:71-75`). `STIT FEATURES` = label predicates
at the pin (`src/stit/phonetics.py:39-51`); they name what a recogniser
must keep, they are not measurers (`:27-29`).

| trait | encoder support (v2 glyphs) | measurer today (tool + file) | calibration status | joint? twin-controlled? | evidence pointer |
|---|---|---|---|---|---|
| Pharyngealisation, sibilant hosts `zˤ sˤ` | `ˤ`/`ˁ` → `pharyngealized` (`phonetics_v2.py:35-36`) | Kabyle L12 hidden-state pair probes via `runtime/probe/kab_probe_score.py:2-9`; identity leg `identity_calib.py` one-vs-rest (`:19-20`, `:56-57`) | **VALIDATED** (both legs separately): marking AUC zˤ.976 / sˤ.928 (`STIT_CAPABILITY_MATRIX.md:25`); identity `z_rest` AUC 0.9952 BA 0.9699, pairs above — MEASURED | Joint-by-intersection only: `identity_calib.py:180-183` reports `marked_and_judged_positive` per token; twin FA comes from the marking probe's plain-twin cells (`kab_probe_score.py:16-19`), not from a single joint gate. Codec condition absent (`identity_calib.py:129`) — MEASURED | `reviews/20261212_nc1/calib2/z_rest.json`, `apply_zrest_130315.json` (real zˤ: marked 139/150, judged z 141/150, both 132/150) |
| Pharyngealisation, cross-manner hosts `tˤ dˤ rˤ ðˤ` | same `ˤ` | Marking probes exist for `ðˤ\|ð` (validated per-context); `tˤ\|t` probe REJECTED (`STIT_CAPABILITY_MATRIX.md:24-26`); identity `ð` vs `t` receipt has pair `ðˤ\|tˤ` = not_tested (n tˤ=14 < 20) | `ðˤ`: marking VALIDATED per-context, joint UNTESTED. `tˤ`: **REJECTED** — MEASURED | No joint for any host; `rˤ` has no probe cell at all — MEASURED | `reviews/20261212_nc1/calib/t_d.json` (overall AUC 0.9652 BA 0.9042, pair not_tested); matrix `:24-26` |
| Uvular place `q` (core lane, no modifier) | base `q` uvular stop (`phonetics_v2.py:101`) | Marking/place probe `q\|k`; identity `identity_calib.py` `q` vs rest | **VALIDATED** as place identity: AUC 0.9806 BA 0.931 one-vs-rest; marking AUC 1.0 pooled (`STIT_CAPABILITY_MATRIX.md:22`) — MEASURED | Identity-vs-`k` only; no modifier leg to join. Twin FA = specificity 0.931 leg. Not a trait-modification joint claim — MEASURED | `reviews/20261212_nc1/calib2/q_rest.json`; matrix `:22` |
| Pharyngeal place `ħ ʕ` | bases `ħ ʕ` (`phonetics_v2.py:122`) | L12 probes `ħ\|h, ħ\|χ, ʕ\|ħ, ʕ\|ʁ`; posterior identity attempt `ħ\|h` | Marking VALIDATED (medial; `ʕ\|ʁ` per-context only, pooled REJECTED) (`matrix:23-24`); identity **UNTESTED**: `hh_vs_h` not_tested and acoustic `level_db` attempt not_tested — MEASURED | No joint: identity leg never passed its floor — MEASURED | `reviews/20261212_nc1/calib/hh_h.json`, `ac_hh_124307.json`; matrix `:23-24` |
| Voicing (fricative `z\|s`, emphatic `zˤ\|sˤ`) | `voiced` flag on bases (`phonetics_v2.py:96-124`) | Acoustic `voicing.py`: periodicity + `low_ratio_db` + Fisher combined (`:35-54`, `:93-109`), same gate (`:17-19`) | **REJECTED** on all three features: periodicity z\|s AUC 0.8894 BA 0.7823, zˤ\|sˤ 0.7676/0.7714; combined 0.9028/0.8396 and 0.9036/0.8295 (below 0.90/0.85 pair gate) — MEASURED | No (rejected rule returns INCONCLUSIVE, `voicing.py:144-145`) — MEASURED | `reviews/20261211_evening/results/night/voicing/calibration_combined_w012.json` |
| Voicing (stops `t\|d`, `k\|ɡ`, `p\|b`) | `voiced` + `devoiced` ̥ / `voiced_diacritic` ᶢ (`phonetics_v2.py:57-59`, v3 keeps them modifiers `schema_v3.py:14`) | Historical: Beja C17 centre-window evaluator (AUC .875/.948 real, 2 speakers, label-placed spans, energy not stop-specific); C21 frame localiser; `scripts/mini_decoded_stop_composition.py:203-233` speaker-disjoint real/codec evaluator for `t\|d` / `k\|ɡ` (`:37`, `:298`) | **UNTESTED** at the joint gate (PARTIAL real-speech cells only; matrix verdict "not stop-specific", generated `ɡ\|k` control weak) — MEASURED | No joint receipt in repo; mini-lab is a separate renderer, its own text disclaims Pocket/language transfer (`mini_decoded_stop_composition.py:387`) — MEASURED | `docs/STIT_CAPABILITY_MATRIX.md:40-43` |
| Aspiration `ʰ`, breathy voicing `ʱ` | `ʰ` aspirated, `ʱ` breathy (`phonetics_v2.py:30-31`); G1 covers aspirated on 18 hosts / 3,752 tokens (`PHONETIC_COVERAGE_G1:19`) | Recogniser feature exists (`aspiration` predicate, pin `phonetics.py:41`); VOT extractor is a design on paper only | **NONE** (recogniser measured UNRELIABLE: emits `ʰ` on 0/45 hi, 0/46 zu real tokens; VOT never built) — MEASURED | No / no | `STIT_CAPABILITY_MATRIX.md:44` |
| Nasalisation (vowel `̃`) / prenasalised `ⁿ` / click-nasal `ᵑ` | combining tilde → `nasalized` (`phonetics_v2.py:44`); `ⁿ` prenasalized (`:38`); v3 `click_nasal` vs `prenasalized` (`schema_v3.py:15-16`, `:233-234`); G1: nasalized 7 vowel hosts | STIT `nasal_vowel` label predicate (pin `phonetics.py:46`); recogniser recall/FA .90/.01 for French nasal vowels (PARTIAL, doc-only) | **UNTESTED** at joint gate (PARTIAL marking cell, unseen-speaker NOT VERIFIED, no identity leg, no modifier-on-consonant cell) — MEASURED | No / twin FA only inside the PARTIAL cell — MEASURED | `STIT_CAPABILITY_MATRIX.md:33`; `PHONETIC_COVERAGE_G1:20-24` |
| Ejectives `ʼ` | `ʼ` → `ejective` (`phonetics_v2.py:39`); G1: 2 hosts (`t͡s t͡ʃ`), 73 tokens (`PHONETIC_COVERAGE_G1:25`) | STIT `ejective` label predicate (pin `phonetics.py:42`); recogniser `representable()` gate (`phonetics.py:170-172`) must pass first | **NONE** (no calibrated cell found in repo or pin receipts) — MEASURED | No / no | Pin `phonetics.py:42,170-172`; coverage `:25` |
| Implosives `ɓ ɗ ʄ ɠ ʛ` | bases (`phonetics_v2.py:135-136`) | STIT `implosive` label predicate (pin `phonetics.py:43`) | **NONE** — MEASURED | No / no | Pin `phonetics.py:43` |
| Palatalisation `ʲ` | `ʲ` → `palatalized` (`phonetics_v2.py:33`) | none found | **NONE** — MEASURED | No / no | `phonetics_v2.py:33` (encoder only) |
| Labialisation `ʷ`, velarisation `ˠ`/`ɫ` | `ʷ` (`:32`), `ˠ` + velarized `ɫ` (`:34`, `:131`) | Shona `zʷ\|z` centroid cue: pooled AUC .815, no held-out-speaker or permutation control | **UNTESTED** (development cue, EXISTS_UNCALIBRATED) — MEASURED | No / no | `STIT_CAPABILITY_MATRIX.md:45` |
| Vowel length `ː` / `ˑ` | `long`, `half_long` (`phonetics_v2.py:28-29`); v3 quantity group (`schema_v3.py:45-46,63`); G1: 23 hosts, 41,058 tokens | Czech recogniser length .73/.01 PARTIAL; Beja CTC margin AUC .718–.725 PARTIAL (below bar); waveform ratio .52–.59 UNAVAILABLE; `scripts/phonetic_evaluator.py` a-vs-aː window features (`:67-116`) with stated limit "exploratory until validated" (`:185`) | **UNTESTED** at joint gate — MEASURED | No joint; `phonetic_evaluator` localises by annotation centre, not generated audio (`:4-8`, `:185`) — MEASURED | `STIT_CAPABILITY_MATRIX.md:46-52`; `phonetic_evaluator.py:185` |
| Consonant length / gemination | same `ː` on consonants; quantity profile per language (`schema_v3.py:74-75`) | Italian/Kabyle cues are label-induced (own-label .90 → class-blind .57); all Italian CTC spans collapsed to one frame | **NONE** usable (UNAVAILABLE as localiser) — MEASURED | No / no | `STIT_CAPABILITY_MATRIX.md:51,63` |
| Retroflexion `ʈ ɖ ɳ ɭ ɻ…` | bases (`phonetics_v2.py:98,105,116,130`) | Tamil L12 probes (`ssl_probe`, IN_STIT case): `ɖ\|d` AUC .999, `ɻ\|r` .999, `ʈ\|t` medial validated, `ɭ\|l` pooled .938/final | Marking **VALIDATED** per-context for stops/liquids; `ɳ\|n` **REJECTED**; joint identity **UNTESTED** (no `identity_calib` receipt for any retroflex pair) — MEASURED | Marking twin-controlled; no joint — MEASURED | `STIT_CAPABILITY_MATRIX.md:29-31` |
| Clicks `ʘ ǀ ǃ ǂ ǁ` + accompaniments | bases (`phonetics_v2.py:133-134`); G1 labels: breathy on 3 clicks, click_nasal 3 hosts, voiced_diacritic 3 hosts (`PHONETIC_COVERAGE_G1:22-24`) | Recogniser: vocabulary-blind, registry rejected; acoustic click-presence cue AUC .84 zu / .89 xh (development, same rate on Shona negative) | **NONE** calibrated (EXISTS_UNCALIBRATED cue; type discrimination .53–.70) — MEASURED | No / no | `STIT_CAPABILITY_MATRIX.md:59-60`; pin `recognition.py:25-26` (clicks unemittable) |
| Tone (Chao 1–5, contour + combining) | `TONE_LEVEL` (`phonetics_v2.py:24`), tone_start/end (`:165-166`), v3 3-point contour (`schema_v3.py:17,44`); lexical-tone langs incl. yo/xh/zu (`:71`) | Yoruba late-vowel F0: H-vs-L AUC .78 (held-out .76), M-vs-L .59 not usable; STIT keeps tone as label only — `segment(..., keep_tone=False)` drops it by default (pin `phonetics.py`, `segment()` docstring) | **UNTESTED** (PARTIAL group-level cue, below gate; M\|L unusable) — MEASURED | No / no | `STIT_CAPABILITY_MATRIX.md:34`; pin `phonetics.py:39-51` (no tone predicate) |
| Front-rounded / open-mid vowels | vowel bases (`phonetics_v2.py:138-151`) | Recogniser cells: front-rounded .75/.00, open-mid/e–ɛ .90/.01 (PARTIAL, doc-only, unseen-speaker NOT VERIFIED) | **UNTESTED** at joint gate — MEASURED | No joint (single-segment identity only) — MEASURED | `STIT_CAPABILITY_MATRIX.md:33` |
| Affricates (tie-bar) | tied segments (`phonetics_v2.py:358-360`); v3 two-event (`schema_v3.py:10-11`) | Recogniser recall .80–.89 FA ≤.01 (PARTIAL) | **UNTESTED** at joint gate — MEASURED | No joint — MEASURED | `STIT_CAPABILITY_MATRIX.md:33` |
| Breathy / creaky phonation | `ʱ`, combining breathy/creaky (`phonetics_v2.py:31,54-55`); G1 breathy: hosts b + 3 clicks, 102 tokens | none found | **NONE** — MEASURED | No / no | `PHONETIC_COVERAGE_G1:22` |
| Dental diacritic, raised/lowered, apical/laminal, rounded diacritics | combining set (`phonetics_v2.py:49-65`); G1 dental 2 hosts/7 tokens, raised 1 host (`PHONETIC_COVERAGE_G1:26-29`) | none found (Czech `r̝` has a centroid cue in STIT `dsp_features.balance_tracks`, pin `dsp_features.py:94-97`, but speakers unknown / rule changed post-hoc) | **NONE** for the diacritic traits; `r̝` cue PARTIAL→**UNTESTED** — MEASURED | No / no | `STIT_CAPABILITY_MATRIX.md:32` |
| Stress `ˈ ˌ` | `STRESS` (`phonetics_v2.py:22`), v3 stress group (`schema_v3.py:45`) | none (stress is dropped by recogniser segmentation by design, pin `recognition.py:125` `ignore_stress`) | **NONE** — MEASURED | No / no | Pin `recognition.py:122-125` |
| Sibilance manner (`s z ʃ ʒ…` vs non-sibilant) | `sibilant=1` flag (`phonetics_v2.py:114-118`) | Acoustic audit features (`acoustic_audit.py:6-9`) through `identity_calib --feature`: `hf_share_db` AUC 0.8649 BA 0.7821; `cog_hz` 0.8349/0.7768 | **REJECTED** (both below 0.90/0.85) — MEASURED | No (this is the check that caught the z\|s two-class blindness, §4) — MEASURED | `reviews/20261212_nc1/calib/ac_sib_124307.json`, `ac_sib_cog_124307.json`; `acoustic_audit.py:12` |
| Place acoustics for `q\|k` (`grave_db`, `cog_hz`) | — | same `--feature` route | **REJECTED**: grave 0.6719/0.6526, cog 0.7000/0.7012 — MEASURED | No — MEASURED | `reviews/20261212_nc1/calib/ac_qk_grave_124307.json`, `ac_qk_cog_124307.json` |

**Historical vowel probe** (`scripts/calibrate_vowel_frame_localizer.py`):
speaker-disjoint presence+quality (`a`/`i`) calibration loop with a codec
variant (`:150-161`, `:129-137`), but no BA/AUC gate, the generated score is
a product heuristic (`:172`), and its own interpretation states calibration
plus transfer are "necessary but not sufficient for phonetic realization"
(`:185`). Status: **UNTESTED** as a joint measurer — MEASURED.

**Content completion is not identity.** `completion_calib.py` runs STIT's
CTC tail verifier on known-answer controls and states it is "kept apart
from phonetic correctness" (`:2-6`); `stit.ctc_tail` itself says thresholds
are NOT calibrated there and the verifier "can check POSITION, never the
contrast" for collapsed phones (pin `ctc_tail.py:23-25`, `:174-177`).
Status for trait claims: NONE — MEASURED.

## 2. Gap analysis against the next acquisitions

**MEASURED** (coverage receipts): G1 has 70 bases / 12 modifier names and
**zero** pharyngealized tokens (`PHONETIC_COVERAGE_G1:11-14,30`); Kabyle
donor adds pharyngealized on r/s/t/z/ð, uvular-host support for `q`, and new
bases ç ħ ʕ ʝ β (`:40-42`). The candidate-donor shortlist's gap key is
1 pharyngealized/uvular · 2 ejective/implosive/breathy · 3 clicks · 4 tone ·
5 retroflex · 6 nasal vowels · 7 front-rounded · 8 length/gemination
(`PUBLIC_DATASET_CANDIDATES_20261215.md:9`), with Zulu as the only verified
clean click route and Georgian/Amharic for ejectives (`:21,102-104`).

| donor need | measurer gap | consequence |
|---|---|---|
| Kabyle: `tˤ`/`rˤ` cross-manner pharyngealisation; `ħ ʕ` identity | `tˤ\|t` marking REJECTED, `rˤ` no probe, `ħ\|h` identity not_tested, `ʕ` identity none (§1) | Only sibilant-host joint claims are measurable today; cross-manner composition claims would be INCONCLUSIVE by the tools' own gates (`identity.py:184-185` pattern; `kab_probe_score.py:18-19`) |
| Tamil: retroflex `ɳ`, geminate quantity | `ɳ\|n` REJECTED; gemination has no usable localiser (§1) | Retroflex stops/liquids measurable (marking only); nasal retroflexion and quantity acquisition claims currently unmeasurable |
| Swahili: prenasalised stops (encoder `ⁿ`, `phonetics_v2.py:38`) — HYPOTHESIS that this is the binding donor trait, as no Swahili contrast cell appears in any receipt read | No prenasalisation probe of any kind | Any `ⁿp/ⁿb/ⁿt/ⁿd` acquisition claim rests on PER/marking-by-eye — INCONCLUSIVE |
| Xhosa/Zulu: clicks (place × accompaniment), breathy-voiced clicks, lexical tone | Recogniser blind to clicks (registry rejected); acoustic cue uncalibrated; tone cue PARTIAL (§1) | Click *type* (.53–.70) and click accompaniments are unmeasurable; only crude presence above the Shona negative could even be argued, and it is not calibrated |
| Yoruba: tone H/M/L, quantity | H\|L PARTIAL .78, M\|L .59 unusable; quantity UNTESTED (§1) | No tone claim can pass the 0.90/0.85 joint gate with the existing F0 cue; mid-tone minimal pairs are invisible to it |
| Georgian/Amharic/Hausa (shortlist gap 2): ejectives, implosives | NONE (§1) | Ejective/implosive acquisition — the cheapest-looking donor wins in the shortlist — has no measurer at all; recogniser representability must be established before any posterior recipe applies |

## 3. Cheapest path per missing trait (HYPOTHESIS unless noted)

**Common gate every path must pass before any acquisition claim**
(HYPOTHESIS, assembled from MEASURED tool contracts): real-speech panel
from the donor language with speaker ids, ≥20 tokens of each class in each
speaker half (`identity_calib.py:131-132`); threshold fit on one half, rates
on the other; AUC ≥ 0.90 and BA ≥ 0.85 overall **and per listed pair**
(`identity_calib.py:138-149`); one-vs-rest evidence with negative-control
classes at FA ≤ 0.05 and at least one tested control, per the STIT pin
(`identity.py:154-159,235-266` at pin) — pair-mode alone is never validated
as identity (`:254-255`); a codec round-trip condition read beside the real
floor (the absent condition in `identity_calib.py:129`); twin FA and
target recall reported together with alignment coverage
(`scripts/` joint reading, `joint_table.py:29-32` pattern).

Panels are named by role only (worker manifests, not paths): *donor real
panel* (target+twin tokens, speaker-labelled), *twin panel* (plain hosts in
the same contexts), *control panel* (other consonants as negative
controls), *codec panel* (donor real audio through the codec), each ≥20
tokens/class/speaker-half.

| trait | cheapest recipe | symbol pairs | panel roles |
|---|---|---|---|
| Voicing, stops | `identity_calib --one-vs-rest` posterior ratio first (recogniser emits p t k b d ɡ); fallback: per-pair acoustic calibration in the `voicing.py` frame but with stop features (closure voicing bar + VOT), freshly gated — the fricative combined weights were REJECTED and must not be transferred (MEASURED receipt, §1) | t\|d, k\|ɡ, p\|b, each its own cell | donor real (voiced+voiceless stops), controls = fricatives/vowels in same windows |
| Aspiration | Acoustic VOT: burst onset to periodicity onset; calibrate via `identity_calib --feature` on the VOT scalar (MEASURED route, `identity_calib.py:21-22`) | pʰ\|p, tʰ\|t, kʰ\|k (word-initial stratum only first) | donor real (Hindi-type aspirating panel), twin = unaspirated stops, controls = fricative onsets |
| Ejectives / implosives | First `representable()` check (MEASURED gate, pin `phonetics.py:170-172`); if blind (expected), hidden-state pair probe in the Kabyle/Tamil mould, validated via STIT `contrast.validate` (word bootstrap AUC-low ≥0.75, permutation null, unseen-word BACC ≥0.7 — `contrast.py:128-130` at pin) | tʼ\|t, kʼ\|k, tʃʼ\|tʃ; ɓ\|b, ɗ\|d | donor real (Georgian/Amharic; Hausa), twin = plain stops, controls = aspirated stops |
| Clicks | Hidden-state pair probes per place (the recogniser recipe is MEASURED-blind); acoustic transient/burst cue only as corroboration, never sole judge | ǃ\|tʃ-type nearest twin per place, ǀ\|t, ǁ\|tɬ, each place its own cell; accompaniment cells (ᵑ, ʱ) separately | donor real (Zulu/Xhosa), twin = pulmonic stops/affricates, controls = Shona-type non-click panel (MEASURED failure mode) |
| Tone | F0-contour cue (speaker-normalised median F0 over vowel thirds) through `contrast.validate`, then one-vs-rest identity leg on the vowel | H\|L and M\|L as separate cells (M\|L is the MEASURED weak point, .59) | donor real (Yoruba), twins = other tone level same vowel, controls = mono-tone language vowels |
| Quantity (vowel) | Duration ratio normalised per speaker/context, class-blind spans (segmenter must distinguish the pair — MEASURED guard, pin `contrast.py:136-140` + `segcheck.py:120-125`); then posterior `ː`-margin as second leg | aː\|a per vowel quality, kept same-quality (iː\|ɪ is quality-confounded, MEASURED `matrix:52`) | donor real, twin = short vowel same context |
| Gemination | Closure+burst duration on class-blind spans; the MEASURED label-induced failure (§1) is the thing to beat | tː\|t, kː\|k, pː\|p (Italian/Kabyle-type panels) | donor real, twin = singleton same context |
| Nasalisation | Posterior recipe if representable, else hidden-state probe; French-type panel first (MEASURED PARTIAL cell exists to re-gate) | ɑ̃\|ɑ, ɔ̃\|ɔ, ɛ̃\|ɛ … per vowel | donor real, twin = oral vowel, controls = nasal consonant contexts |
| Palatalisation / labialisation | Hidden-state probe (recogniser strips/discards `ʲ` by default in STIT comparisons, pin `recognition.py:125`) | tʲ\|t, kʲ\|k; zʷ\|z re-gated with held-out speakers + permutation (MEASURED missing controls) | donor real, twin = plain host |
| Retroflex joint legs | `identity_calib --one-vs-rest` on already-validated marking probes | ɖ vs {d,t}, ʈ vs {t}, ɭ vs {l}, ɻ vs {r}; controls = dentals | Tamil donor real panel (existing probe panel roles) |
| Pharyngealisation cross-manner | Rebuild `tˤ\|t` marking probe per-context (position-stratified, as for `ðˤ`); identity leg `tˤ` vs {t, sˤ, k} one-vs-rest; `ħ\|h` identity needs ≥20 ħ tokens per half (MEASURED not_tested reason) | tˤ\|t, rˤ\|r new; ħ vs {h,χ,ʕ} | Kabyle donor real panel, controls = other emphatics |
| Breathy phonation | Spectral-tilt/HNR acoustic scalar via `--feature`, or hidden-state probe | bʱ\|b, dʱ\|d (Gujarati-type panel) | donor real, twin = modal voiced stop |

## 4. Explicit non-claims — things often mistaken for measurers

- **PER alone.** PER is a floor cell, not a trait judge: STIT records it as
  `FLOOR` beside real-speech cells (pin `phonetics.py:208-209`), and
  `recognition.py` PER/gross-content measures content, not contrasts
  (pin `recognition.py:31-41`). A PER drop cannot attribute a trait.
- **Marking-only probes.** A pair probe "measures SEPARATION… It does not
  say what was produced" (pin `identity.py:3-5`); marking without identity
  "is not an acquired segment" (`:341-348`). `identity.py:5-7` gives the
  concrete failure: a token decoded as ðˤ or sˤ passes a zˤ marking probe.
  The exploratory `joint_table.py:44` and `identity_summary.py:2-6`
  decoders are explicitly not the calibrated rule.
- **Two-class posterior ratio without one-vs-rest.** Blind to third sounds
  and deletions: MEASURED in `apply_zs_130315.json` vs `apply_zrest_130315.json`
  (seed XZS-s2: two-class "judged z" 78/150, one-vs-rest 46/150, joint 30/150,
  while the marking probe still fired 108/150). This is why the pin refuses
  to validate pair mode (`identity.py:254-255` at pin).
- **Teacher-forced loss patterns.** `split_loss_eval.py` is a loss-space
  discriminator; its own docstring states generation drift "requires
  external PER-up evidence" and the loss pattern alone proves nothing
  (`:130-132`), and its classifier constants are "stated, not calibrated"
  (`:123-125`). Loss movement is not a phonetic measurement.
- **EOS / stopping tools.** `eos_offline_roc.py` scores stop triggers on
  logged traces (`:2-6`); `stage0_audio.py` is an energy estimate with
  `vad_ground_truth: False` (`:4-5`, `:137-138`). Neither judges a segment.
- **Content completion.** `completion_calib.py` + `stit.ctc_tail` judge
  whether expected phones are present up to a cut, "kept apart from
  phonetic correctness" (`completion_calib.py:2`); collapsed phones are
  checked for position, never contrast (pin `ctc_tail.py:174-177`).
- **Acoustic features without their gate.** `hf_share_db`/`cog_hz`/`grave_db`
  and the voicing periodicity features all have REJECTED receipts (§1):
  descriptive spectra are not measurers until the pair gate passes.
- **Encoder support.** `phonetics_v2`/`schema_v3` glyphs and STIT
  `FEATURES` predicates are label inventories. Support in the encoder
  (`ˤ`, `ǀ`, `ʼ`, tone contours…) says the model can be *told* the
  contrast; it says nothing about whether realisation can be *measured*.
- **The stricter `identity.py` rule as currently shipped.** Its calibration
  is in-sample and lacks as-if-target alignment by its own stated limits
  (`identity.py:27-33`); quoting its cells as validated would contradict
  its refusal guard (`:186-187`). PATCHED ≠ VERIFIED.

## Deviations / limits of this inventory

- Receipts were read from the checkout only; worker-only panels, probe
  weights and the Kabyle/Tamil probe registries were not inspected
  (no worker access, per instructions), so "no receipt found" means
  *none in this repo*, which is the correct standard for a claim that
  must be checkable from the repo.
- STIT was read at the pin `8b9631f` via `git show`, as instructed; the
  UPB-side `identity_calib.py` receipts predate the pin's stricter
  negative-control requirement, and §1/§3 keep those two standards
  explicitly separate.
- Swahili's binding trait in §2 is marked HYPOTHESIS: no Swahili contrast
  receipt was found in the material read.
