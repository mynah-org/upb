# Arabic pronunciation fidelity — diagnosis on the 2026-12-27 diagnostics pack

Date: 2026-12-28. Mac-only CPU diagnosis. No audio was listened to by the
author: **every perceptual/pronunciation claim below is UNVERIFIED**. The
only listening evidence is the owner's qualitative report recorded in the
pack identity (which covers Italian tension, not Arabic segmental quality);
the pack subtitle calls the Arabic line "an experimental candidate". All
numbers below come from executed code (`analyze_arabic.py` →
`arabic_rows.json`, this directory) unless a source file is named.

Inputs: `~/Downloads/UPB_diagnostics_internal_20261227/manifest.json`
(12 rows: 10 `ar`, 2 `it`) and its `audio/` dir (64 files). The frozen
Dec-27 gallery under `reviews/20261227_gallery_lan/` holds **no ar
manifest** (checked: `entries_gen.json` generates only sw/xh/yo; ar rows are
reused Dec-24 generations evidenced in `evidence/diag_base78.jsonl`,
`evidence/scores_base78.jsonl`, `evidence/assemble_audit.json`). Nothing
frozen was regenerated.

Headline (measured, acoustic proxies only): generated speech spans are
shorter than reference in 9/10 ar rows (median gen/ref span ratio 0.662),
the crude articulation-rate proxy is higher in 10/10, internal energy-proxy
pauses ≥120 ms occur in 9/10 references but 1/10 generations, and the
manifest's own recognizer scores PER 0.40–0.63 on every row under a
`NOT_VALIDATED_NO_FLOOR` validity flag. Frontend provenance for ar is
unrecorded (below), so none of this yet separates a frontend defect from a
realization defect.

## 0. Checkpoint and row identity (verified)

- Per-row `checkpoint_label`, `frontend_id`, `ipa_route`,
  `ipa_route_status` are **null on all 10 ar rows** (executed check on the
  manifest). The D3b@3000-R1 identity therefore rests on the pack-level
  `identity` block, not per-row labels: `checkpoint_path`
  `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`, step 3000, sha256
  `ee831b2b…ed1`, weights ema, cfg 2.0 / temp 0.3 / seed 11 / max_frames 375
  / eos_threshold −1.0 / eos_countdown 1 / voice_sec 5.0. This matches the
  registry mapping D3b@3000-R1 = `SEQSTEP5D3BAR-S23R1`
  (`reviews/20261225_phonetic/ATLAS.md`,
  `reviews/20261227_gallery_lan/METADATA_BACKFILL.md`). **Verified.**
- All 10 ar rows carry `seed: 11`. The 10 rows are 6 unique texts × prompt
  variants (base, `_altA`, `_altB` for two texts), not 10 independent texts.
- Pack-level `frontend_id` is the descriptive string
  `"true IPA per row (results.json ipa; sent IPA on each card)"` — a pointer
  to the worker generation record, not a frontend identity (no name,
  revision, table hash, or route). `reviews/20261227_gallery_lan/METADATA_BACKFILL.md`
  §"Route/frontend — honestly unverified" and `docs/IPA_FRONTEND.md` agree:
  route is `route_not_recorded`, never to be back-filled with a guessed
  default.

## (a) Frontend table per row

`expected_ipa` is **null on all 10 ar rows** (and on the 2 it rows), so the
requested expected-vs-used character diff **cannot be computed from this
manifest**; no diff is fabricated. Per row: `expected_ipa = None`,
`used_ipa = <verbatim below>`, divergence = "unmeasurable — expected_ipa
missing". What *is* mechanically checkable locally is reported instead:
diacritic presence in the source text, token counts in `used_ipa`, stale
`prompt_ipa` copies (alt variants), and internally anomalous tokens.
Linguistic correctness of any `used_ipa` token is **UNVERIFIED** without a
native-speaker/expert correction (arm B in §e).

Token-count definitions (executed in `analyze_arabic.py`): long-vowel =
vowel+`ː`; geminate = consonant+`ː` (e.g. `dː`, `nː`, `sˤː`) or doubled
consonant letter; emphatic = contains `ˤ` or ṭ/ṣ/ḍ/ẓ; pharyngeal = `ħ`/`ʕ`;
uvular = `q`/`χ`/`ʁ`/`ɣ`. No ar `used_ipa` contains a stress mark (`ˈ`):
10/10 rows, executed check.

| row id (short) | text diacritics | used_ipa (verbatim) | ː total / longV / geminate | emphatic | pharyngeal | uvular |
|---|---|---|---|---|---|---|
| 25190608 | 1 (ِ in واستزِد) | `ħiː dːjaːr djaːr d͡ʒalaq waːsatazid` | 5 / 4 / `dː`×1 | 0 | `ħ`×1 | `q`×1 |
| 25190608_altA | 1 | same as base | 5 / 4 / `dː`×1 | 0 | `ħ`×1 | `q`×1 |
| 25190608_altB | 1 | same as base | 5 / 4 / `dː`×1 | 0 | `ħ`×1 | `q`×1 |
| 19532641 | 1 (ً in حقاً) | `ħaqan lamaːðaː` | 2 / 2 / — | 0 | `ħ`×1 | `q`×1 |
| 24052986 | 30 (full vocalisation + shadda ×3) | `fakaʔanːa dːiːna ʔaqwaː qaːʕidatin fiː sˤalaːħi dːunjaː waːstiqaːmatihaː` | 12 / 9 / `nː`,`dː`,`dː` | `sˤ`×1 | `ħ`×1, `ʕ`×1 | `q`×3 |
| 24052986_altA | 30 | same as base | 12 / 9 / `nː`,`dː`,`dː` | `sˤ`×1 | `ħ`×1, `ʕ`×1 | `q`×3 |
| 24052986_altB | 30 | same as base | 12 / 9 / `nː`,`dː`,`dː` | `sˤ`×1 | `ħ`×1, `ʕ`×1 | `q`×3 |
| 28272318 | 0 (undiacritised) | `tuːm kaːn ladiːh ʃaʔ maham laquːlah walakan maːriː kaːnat taqaːtˤaʕah baʔisatamaraːr` | 9 / 9 / — | `tˤ`×1 | `ʕ`×1 | `q`×2 |
| 32907365 | 0 (undiacritised) | `qaːran ʔad͡ʒaːbatak maʕ tuːm` | 3 / 3 / — | 0 | `ʕ`×1 | `q`×1 |
| 24039826 | 0 (undiacritised) | `liːsaʔal sˤːaːdaqiːn ʕan sˤadaqaham waʔaʕad lilkaːfariːn ʕaðaːbaː ʔaliːmaː` | 10 / 9 / `sˤː`×1 | `sˤ`×2 | `ʕ`×3 | `q`×2 |

Source texts (verbatim; prompt_text in `arabic_rows.json`):
25190608 family `حي الديار ديار جلق واستزِد`;
19532641 `حقاً ؟ لماذا ؟`;
24052986 family `فَكَأَنَّ الدِّينَ أَقْوَى قَاعِدَةٍ فِي صَلَاحِ الدُّنْيَا وَاسْتِقَامَتِهَا`;
28272318 `توم كان لديه شئ مهم لقوله، ولكن ماري كانت تقاطعه بإستمرار.`;
32907365 `قارن اجابتك مع توم`;
24039826 `ليسأل الصادقين عن صدقهم وأعد للكافرين عذابا أليما`.

Stale `prompt_ipa` (mechanical, executed): in the 4 alt variants the
recorded `prompt_ipa` is byte-identical to the base variant's while
`prompt_text` is a different utterance —

- 25190608_altA: prompt_text `تُصنع الجبنة من الحليب.` but prompt_ipa
  `ʔasaʔat faʔaħasan biː d͡ʒahadah` (= base prompt_text `أسأت فأحسن بي جهده`).
- 25190608_altB: prompt_text `محمد وعيسى رسولا الله.` but same stale prompt_ipa.
- 24052986_altA: prompt_text `بشكل عام ، من يزور أهله أكثر ، الأولاد أم البنات ؟`
  but prompt_ipa `huː rad͡ʒal naʃiːtˤ` (= base `هو رجل نشيط.`).
- 24052986_altB: prompt_text `أَنْتَ رَجُلٌ طَيِّبٌ.` but same stale prompt_ipa.

Whether `prompt_ipa` is consumed at serving time (vs voice audio only) is
**UNVERIFIED locally** — that decides whether these 4 rows are a serving
defect or a metadata-only defect (§d).

Internally anomalous token (mechanical): row 24039826 contains `sˤː` — a
length mark attached to an emphatic consonant, immediately followed by a
long vowel (`sˤːaː…`). Under the repo segmenter (default config, probed
locally) it segments as one segment `sˤː` carrying long+pharyngealised
flags, distinct from `sˤ`+`aː`. Whether it is a frontend error is
**UNVERIFIED linguistically**, but it is the only `ː`-on-emphatic token in
the 10 rows and is a prime arm-B correction candidate. Geminate notation
`dː`/`nː` in rows 25190608/24052986 is at least systematic (also present
where the diacritised text carries shadda); its correctness is likewise
UNVERIFIED here.

Frontend status for ar under repo rules: `docs/IPA_FRONTEND.md` documents
historical eSpeak routes only for `cs/en/hi/it` and candidate MIT tables
only for `sw/xh/yo`; **ar appears in neither list, and no Arabic G2P code
or table was found in `upbn/` or `experiments/`** (searched). Per
`AGENTS.md`, future authoritative rows need a reviewed candidate-MIT table
with hashes or an explicit declared historical route; this pack has
neither for ar, so its ar IPA is **non-authoritative** (`route_not_recorded`),
not a silent fallback that may be relabelled.

## (b) Acoustic REF-vs-GEN table (executed: `analyze_arabic.py`, raw audio @16 kHz)

Method: energy bounds = first/last 25 ms frame above max(peak−35 dB, −60 dBFS);
pauses = below-threshold runs ≥120 ms inside span (**energy proxy, not VAD**);
articulation = crude energy-envelope peak count / span (**proxy, not syllable
counting**); F0 = librosa.pyin 50–400 Hz, voiced frames only, <8 voiced ⇒
missing (never 0). Full per-row values (duration, lead, RMS mean, dynamic
range, F0 IQR/p10/p90, nuclei counts) are in `arabic_rows.json`; the table
below carries the decisive columns. REF spans here reproduce the pack's own
diagnostics spans exactly on checked rows (e.g. 2.845 s / 1.605 s row 0),
which validates the energy-bound implementation against the worker pass.

| row (short) | span REF→GEN (s), ratio | F0 median REF→GEN (Hz) | articulation proxy REF→GEN (/s) | pauses ≥120 ms REF→GEN (longest) | trail REF→GEN (s) |
|---|---|---|---|---|---|
| 25190608 | 2.845→1.605, 0.564 | 94.9→133.5 | 3.87→4.98 | 1→0 (0.16→0) | 0.301→0.155 |
| 25190608_altA | 2.845→1.525, 0.536 | 94.9→141.4 | 3.87→5.90 | 1→0 (0.16→0) | 0.301→0.215 |
| 25190608_altB | 2.845→1.745, 0.613 | 94.9→124.5 | 3.87→5.16 | 1→0 (0.16→0) | 0.301→0.265 |
| 19532641 | 1.985→0.815, 0.411 | 271.6→missing* | 4.03→6.14 | 2→0 (0.60→0) | 0.671→0.165 |
| 24052986 | 5.145→3.725, 0.724 | 101.7→127.5 | 3.11→3.76 | 1→0 (0.60→0) | 1.115→0.165 |
| 24052986_altA | 5.145→3.145, 0.611 | 101.7→158.7 | 3.11→4.77 | 1→1 (0.60→0.17) | 1.115→0.215 |
| 24052986_altB | 5.145→3.715, 0.722 | 101.7→239.2 | 3.11→5.38 | 1→0 (0.60→0) | 1.115→0.155 |
| 28272318 | 5.925→4.215, 0.711 | 146.4→138.2 | 3.71→4.03 | 2→0 (0.42→0) | 1.333→0.275 |
| 32907365 | 1.565→1.795, 1.147 | 211.3→215.6 | 3.83→4.46 | 0→0 (0→0) | 0.515→0.135 |
| 24039826 | 4.965→3.755, 0.756 | 114.9→120.3 | 3.83→5.06 | 2→0 (0.53→0) | 1.031→0.185 |

Counts quoted from the executed run (10 ar rows; 20 sides measured, 0 files
missing): gen span < ref span in **9/10** (median ratio **0.662**; only
32907365 longer, 1.147); articulation proxy higher in gen in **10/10**;
pauses ≥1 in ref **9/10** vs gen **1/10**; gen trailing silence 0.135–0.275 s
in all rows (ref file tails are recording tails and are not directly
comparable — file-format confound, stated not hidden). RMS-level shifts are
mixed (gen−ref within-span mean: −3.2…+10.8 dB; largest +10.8 dB on
24052986_altB, whose prompt is a different speaker — see F0 note).

Caveats, all measured in this run: (i) F0 p90 saturates at the 400 Hz pyin
ceiling on **6/10 generations** (0/10 references) and row 25190608-gen shows
an implausible IQR of 280 Hz — octave/ceiling artefacts; those p90/range
values are **unreliable and must not be read as pitch range**. Medians are
usable with caution. (ii) Row 19532641-gen yields only 7 pyin-voiced frames
⇒ F0 recorded as missing under the stated rule (the pack's autocorrelation
pass found 31 frames there; method difference, not silence). (iii) Alt-prompt
rows' GEN F0 tracks the alt prompt speaker (e.g. 24052986_altB gen median
239.2 Hz vs ref 101.7 Hz), so REF-vs-GEN F0 divergence on alt rows is
prompt-driven by design and is not evidence about the reference speaker.
(iv) Faster proxy rate + shorter spans + vanishing pauses are consistent
with the owner's qualitative "rushed" impression **in general terms only**;
segmental pronunciation fidelity cannot be read off these proxies
(**UNVERIFIED perceptually**).

Manifest recognizer values (for context, not as calibrated evidence):
`recognised_per` = 0.625, 0.458, 0.625, 0.545, 0.481, 0.519, 0.404, 0.444,
0.450, 0.491 across the 10 rows; source `zipa-small-crctc-500k (onnx,
ctc-greedy) via stit.phonetics`. The gallery scoring evidence marks these
`per_validity: NOT_VALIDATED_NO_FLOOR`, `per_valid: false`
(`reviews/20261227_gallery_lan/evidence/scores_base78.jsonl`), and the
worker diagnostics' own ar-axes pass already shows the recognizer dropping
length/emphasis tokens on these generations (e.g. row 25190608: long-vowel
tokens 4 ref / 4 errors) — with no reference-audio floor measured through
the same recognizer, recognizer incapacity and model error are confounded
(§e evaluator design).

## (c) Separation: frontend-error candidates vs realization-error candidates

The requested split on `expected_ipa != used_ipa` **cannot be populated**:
`expected_ipa` is null on 10/10 ar rows. Substituting only mechanically
checkable evidence:

**Frontend-error candidates (recorded inconsistency, correctness UNVERIFIED):**

1. Rows 25190608_altA, 25190608_altB, 24052986_altA, 24052986_altB — stale
   `prompt_ipa` (verbatim in §a). If serving consumes `prompt_ipa`, these 4
   rows condition on the wrong prompt text's phonetics; if it consumes only
   prompt audio, they are metadata defects with no acoustic effect. Either
   way they must be excluded or repaired before these rows are used as
   evidence about anything else (worker check, §d).
2. Row 24039826 — token `sˤː` (`sˤːaːdaqiːn`): the sole length-marked
   emphatic in the panel; segmentation differs from `sˤ`+`aː`. Prime
   correction candidate for arm B; linguistic verdict UNVERIFIED here.
3. Rows 28272318, 32907365, 24039826 — undiacritised source text (0
   diacritics): every short-vowel, gemination and homograph choice in
   `used_ipa` is an unaudited frontend decision. Specific tokens (e.g.
   28272318 `maham`, `baʔisatamaraːr`) are **flagged for expert review,
   not asserted wrong** — this diagnosis has no basis to correct Arabic
   phonology, and any such assertion would itself be UNVERIFIED.
4. All rows — no stress marks in `used_ipa` (10/10). Whether the training
   ar IPA carried stress is unknown locally (§d); absence at serving is a
   fact, its causal role is a hypothesis tested by arm C (§e).

**Realization-error candidates (acoustics diverge; frontend may be clean):**

- The cleanest case is **24052986 base**: fully diacritised text (30 marks),
  consistent prompt_ipa, no anomalous token — yet span ratio 0.724,
  articulation proxy 3.11→3.76, pauses 1 (0.60 s) → 0. Whatever the correct
  IPA is, the rendering does not match the reference timing under any IPA
  reading of that text. (Segmental correctness remains UNVERIFIED.)
- Rows 25190608 base, 19532641, 28272318, 32907365, 24039826 (base prompt,
  no stale copy) also diverge acoustically (ratios 0.41–1.15, proxy rate up
  in all). For the three undiacritised rows a frontend contribution cannot
  be excluded (item 3 above) — these are *joint* candidates, not pure
  realization evidence.
- Row 32907365 is the exception that disciplines the story: span ratio
  1.147 (generation *longer*) yet articulation proxy still higher
  (3.83→4.46) and manifest PER 0.45. Duration matching alone would not have
  certified this row either.

Net: **no row can be certified frontend-clean** (expected_ipa missing
everywhere), and **no row's segmental pronunciation can be certified wrong**
by listening (none done) or by the uncalibrated manifest recognizer. What
is established is (i) 4 rows carry a recorded prompt_ipa inconsistency,
(ii) 1 row carries a mechanically anomalous token, (iii) timing/rate/pause
structure diverges on 10/10 rows under stated proxies, most cleanly on the
fully-diacritised 24052986 base row.

## (d) Training/serving equivalence: what is checkable locally, what needs a worker

Locally checkable now (done above): pack identity ↔ D3b@3000-R1 registry;
per-row `used_ipa`/`prompt_ipa` internal consistency; segmenter behaviour
under the repo default `SegmenterConfig` (`upbn/phonetics_v2.py`: `dː`,
`sˤː` segment as single tokens with long flag); absence of any ar frontend
code/table/receipt in the repo; `docs/IPA_FRONTEND.md` route lists (ar in
neither historical-eSpeak `cs/en/hi/it` nor MIT `sw/xh/yo`).

**Not checkable locally — needs worker artifacts (exact list):**

1. The D3b training pool/manifest's ar donor rows: their `ipa` column for
   the same source ids (25190608, 19532641, 24052986, 28272318, 32907365,
   24039826 or their donor-pool equivalents), the pool's frontend receipt
   (implementations/table hashes, route per row), and whether training IPA
   used the same conventions as serving `used_ipa` (consonant+`ː` geminates,
   `sˤː`, stress absence, vowel choices on undiacritised text). The ar donor
   pool's split membership is explicitly unrecorded
   (`METADATA_BACKFILL.md`: held_out null for ar), so even train/test status
   of these texts is worker-side information.
2. The serving generation record on the worker
   (`exp/nc1/GALLERY20261224/gen/results.json` per `METADATA_BACKFILL.md`):
   char-equality of per-row sent IPA vs this manifest's `used_ipa`, and
   whether `prompt_ipa` enters `eval_upb_native.py` conditioning at all.
3. The pinned serving bundle's config (`eval_0e369e6/upbn_e58f996` per
   `reviews/20261227_gallery_lan/entries_gen.json`): its `SegmenterConfig`
   (stress handling, sequential modifiers, feature_version) vs the training
   config — a silent normalization difference here would make identical IPA
   strings reach the encoder as different segments.
4. Reference audio through the manifest recognizer (floor): run
   zipa-small-crctc-500k on the 6 unique REF wavs. If REF PER is also
   ~0.4–0.6 with length/emphasis tokens dropped, the manifest PERs measure
   the recognizer, not the model. This is the cheapest decisive worker CPU
   job and should precede any GPU arm.

Until 1–3 are produced, statements of the form "serving IPA = training IPA"
for ar are **UNVERIFIED**, and the pack's ar rows are non-authoritative
frontend-wise (§a) regardless of acoustic findings.

## (e) Controlled LAN experiment spec (preregistration draft — needs owner/Neon review before queueing)

**Matched controls (all inference arms A–C):** checkpoint
D3b@3000-R1 = `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt` sha
`ee831b2b…ed1`, weights ema (verified §0; per-row `checkpoint_label` is null
in the pack, so the queue entry must pin path+sha itself); the 6 unique
texts / 10 prompt variants of this pack; identical prompt audio (first 5.0 s)
and, where the serving path uses it, identical prompt_ipa handling; seed 11;
cfg 2.0, temperature 0.3, max_frames 375, eos_threshold −1.0,
eos_countdown 1 (pack identity generation_config). Only the target IPA
string changes between arms. Precondition: §d items 2–3 answered and the
4 stale-prompt_ipa rows either repaired or excluded by a rule written
before generation — otherwise arm differences on those rows are
uninterpretable.

- **Arm A — current IPA:** `used_ipa` verbatim per row. This is the control
  the pack already embodies (regenerate only if the serving bundle/config
  differs from the pack's; else reuse pack audio as arm A).
- **Arm B — independently corrected IPA:** a native-Arabic phonetician who
  did not author the current frontend and is blind to all generated audio
  produces corrected IPA from text + reference transcript alone (diacritising
  undiacritised texts first); disagreements with current IPA are adjudicated
  against the text, never against model output. The corrected strings,
  adjudication log, and frontend receipt (author, date, method, hashes) are
  frozen before generation. Prompt_ipa is corrected to match prompt_text in
  the same pass (confound declared: if §d.2 shows prompt_ipa unused at
  serving, this sub-change is inert and B isolates target IPA).
- **Arm C — B + explicit stress/duration encoding:** arm B strings plus
  expert-marked stress (`ˈ`) and length/gemination made explicit under the
  *existing* serving convention (vowel+`ː` long; consonant+`ː` geminate —
  no new encoding convention, since an untrained convention would test
  encoding novelty, not pronunciation). Segment identities identical to B;
  only suprasegmental/length marks differ, enumerated per row in the frozen
  manifest.
- **Arm D — targeted intervention (conditional, second stage):** only if
  A≈B≈C under the independent evaluator (§f). A short Track-S continuation
  (§f), then inference with arm-B IPA. D is not IPA-matched to A–C by
  construction (checkpoint differs); its matched control is a replay-only
  continuation (§f), so D−control isolates the ar-data intervention.

**Evaluator — independent of the manifest recognizer (binding choice):**
the manifest `recognised_*` values come from `zipa-small-crctc-500k`
via `stit.phonetics`, flagged `NOT_VALIDATED_NO_FLOOR` /
`per_valid: false`, with no reference-audio floor and demonstrated
length/emphasis token dropping on these very generations. Scoring arm B
with it would be circular twice over: (i) same-tool — a frontend
correction that adds `ː`/`ˤ` distinctions the recognizer cannot output on
*real* Arabic would score worse while sounding better (or vice versa);
(ii) uncalibrated — without a REF floor, PER differences cannot be
attributed to the model. Concrete independent options, in order:

1. **Second recognizer family, calibrated on real ar first:** a different
   architecture/tokenizer (e.g. MMS/wav2vec2-IPA or Whisper-based phoneme
   decoding) run on the 6 REF wavs + a held-out real-ar calibration set;
   per-token-class floor (emphatic recall, long-vowel recall, geminate
   recall, and twin false-alarm rates) frozen before any arm is scored.
   Arms are judged floor-relative (arm − REF on the same sites), paired.
2. **Phone-level forced alignment with a different model** (e.g. MFA with
   an Arabic acoustic model + the frozen B dictionary): duration and
   identity evidence at the specific emphatic/long/geminate sites of each
   text, independent of a CTC recognizer's token inventory.
3. **Native-speaker ABX / minimal-pair identification:** blind listeners
   identify target contrasts (s~sˤ, t~tˤ, singleton~geminate, short~long)
   in REF and arm outputs; this is the only option that directly measures
   perceptual pronunciation, and the only listening evidence that would
   supersede UNVERIFIED status. (Owner qualitative listening alone is not
   a calibrated substitute.)

Options 1+2 are the minimum pair (agreement of two independent automatic
evaluators); 3 is the confirmatory endpoint for any promotion claim.

**Falsification criteria (proposal for preregistration; thresholds to be
frozen with Neon/owner before queueing):** primary endpoint = floor-relative
token-class recall minus twin false alarm on emphatic + long-vowel +
geminate sites, paired by row/prompt. (i) Frontend hypothesis falsified if
B−A recall−FA ≤ 0 with its interval covering 0 while span/rate proxies also
do not move toward REF → IPA correction is not the bottleneck; proceed to D
consideration. (ii) Stress-encoding hypothesis falsified if C−B ≈ 0 on the
same endpoint. (iii) Any arm claiming improvement must preserve the REF
floor comparison (its outputs scored against the same frozen evaluator
calibration) and must not degrade span ratio toward exaggeration past REF
(durations are reported, never used as the primary endpoint — row 32907365
shows why). Acoustic proxies from `analyze_arabic.py` are secondary,
report-only endpoints in all arms.

**GPU-h estimates (planning estimates, UNVERIFIED):** queue precedent in
`reviews/20261227_gallery_lan/entries_gen.json` prices a 6-generation entry
at 0.05 GPU-h. Arms A–C at 10 generations each: ≤0.1 GPU-h generation per
arm, ≤0.05 GPU-h-equivalent scoring allowance; total A–C ≈ **0.3–0.5 GPU-h**
(plus CPU evaluator calibration, no GPU). Arm D: 300–500-step continuation
(see §f) ≈ 0.4–1.2 GPU-h including its replay-only control and generation —
to be re-estimated from the actual launcher's step rate before queueing,
never by editing a ceiling.

## (f) Smallest informative training intervention IF backbone-limited

Decision rule first: **a frontend-only fix suffices to test first, and no
training is justified until arm B fails under the independent evaluator.**
A−C cost ~0.3–0.5 GPU-h and cleanly separate frontend from realization;
training before that risks teaching the backbone to reproduce a wrong
frontend's vowel choices on undiacritised text.

If B (and C) still fail on emphatic/long/geminate recall−FA while REF
floors are established, the smallest informative intervention is a
**300–500-step Track-S continuation** from D3b@3000-R1 (ema parent, plain
flow-matching objective, no new loss/module per `docs/SUPERVISED_TRACK.md`):

- **Donor data:** licence-clean real ar speech (CC0/CC-BY sources with
  receipts, e.g. Common Voice / FLEURS strata already used for this panel)
  *selected by contrast coverage* — rows carrying sˤ/tˤ/ðˤ, ħ/ʕ, q, long
  vowels and consonant-geminate `ː` sites — with IPA produced by the frozen
  arm-B frontend procedure so training and serving conventions match by
  construction (this closes §d.1 for the new pool only; it does not
  retroactively certify D3b's original training IPA).
- **Retention controls:** balanced replay of the parent's non-ar languages
  at matched step count, plus a **replay-only control continuation**
  (identical steps/seed/LR/schedule, no ar donor rows) — D−control is the
  causal estimate; parent-vs-control measures continued-training drift.
- **Retention panel:** pre-registered spot checks on parent capabilities
  (e.g. the gallery it/en rows and existing twin panels) scored with the
  same frozen independent evaluator before/after; a target-contrast gain
  bought by parent regression beyond the control arm is a failed
  intervention, however large the ar gain.
- **Acceptance:** D beats both B-on-D3b and the replay-only control on the
  §e primary endpoint with twin false alarm not degraded, retention panel
  within control drift, and span/pause proxies moving toward (not past)
  REF. Any gate failure is kept and published as-is; gates are not weakened.

If even D cannot move the endpoint, the remaining hypotheses are
representation/architecture-level (compositionality track), not data-volume
— per `AGENTS.md` the problem is not to be replaced by "more languages"
or per-language fine-tuning.

## Provenance, reproducibility, unverified items

- Script: `reviews/20261228_cont/arabic/analyze_arabic.py` (numpy + librosa
  0.11, checked present). Run: `python3 reviews/20261228_cont/arabic/analyze_arabic.py`
  → `arabic_rows.json` (10 ar rows; 0 missing audio files; 1 pyin-missing
  F0 side recorded as missing, never 0). No tests were added; the script was
  smoke-run with `--limit 1` then run in full.
- NOT verified: all perceptual pronunciation claims (no listening done);
  linguistic correctness of every IPA token (needs arm-B expert); training
  IPA and serving-bundle config equivalence (§d.1–3, worker-side); prompt_ipa
  consumption at serving; GPU-h figures (planning estimates); the frozen
  gallery PDF/manifests (not regenerated, by instruction).
- Evidence classes: span/rate/pause/F0/count numbers = MEASURED under the
  stated proxy definitions; frontend-error labels for stale prompt_ipa =
  MEASURED inconsistency (acoustic effect INCONCLUSIVE); realization-error
  attribution = HYPOTHESIS pending arms A–D; segmental pronunciation quality
  = UNVERIFIED.

## Coordinator errata post-Neon round-3 (2026-12-28) — supersedes §(e) where they conflict

Neon Q2 (REVISE) verified in source by the coordinator; adopted:

1. **Falsification rule fixed.** §(e)'s "falsified if B−A ≤ 0 with interval
   covering 0" is invalid (an interval covering 0 is INCONCLUSIVE, AGENTS
   Rule 1). Replacement: pre-register a minimum effect δ_min; the frontend
   hypothesis is falsified only if the UPPER CI bound of B−A < δ_min on the
   powered panel. Otherwise the verdict is INCONCLUSIVE and the panel grows.
2. **Power.** The pack's 6 unique texts / 4 emphatic tokens / 1 seed cannot
   carry the primary endpoint. LAN panel: ≥30 utterances (balanced emphatic
   vs twin, pharyngeal, uvular, long/short vowel, geminate/singleton,
   diacritised vs undiacritised strata) × ≥3 seeds.
3. **OOD-convention gate.** §d.1/§d.3 (D3b training IPA inventory +
   SegmenterConfig) must run BEFORE arms B/C are frozen. If D3b Arabic was
   trained without stress marks or the segmenter strips them, arm C is
   dropped (no-op or OOD confound), not run.
4. **2×2 decision matrix** (segmental recall−FA × timing proxies), specified
   before queueing: B−A segmental↑/timing flat ⇒ frontend segmental repair
   + shared timing deficit (proceed to temporal arms, not D alone); both↑ ⇒
   frontend dominant; both flat (upper CI < δ_min) ⇒ falsified per (1);
   segmental flat/timing↑ ⇒ report, do not claim pronunciation gain.
5. **Evaluator:** forced alignment (MFA-style) gives duration evidence only;
   segmental identity needs competing-hypothesis scoring (LL(sˤ)−LL(s) etc.)
   plus a calibrated Arabic ASR check on REF. Arm B targets are scored
   against their intended phones, REF against an expert transcription of REF.
6. **Arm D guard:** held_out is null for ar today; verify text/speaker
   disjointness and add EOS/caps8 to the retention panel before any
   continuation; frame D as missing-contrast acquisition, not fine-tuning.
