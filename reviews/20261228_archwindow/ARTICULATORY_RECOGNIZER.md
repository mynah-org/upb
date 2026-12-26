# Open-inventory articulatory recognizer — feasibility study (Task C, 2026-12-28)

Mac-only study. Zero SSH, zero DGX, zero GPU-h, no downloads except one light
web fetch (HUGGING FACE model card, §7). Evidence classes: MEASURED (recorded
receipts quoted), INVENTORY (code read locally), HYPOTHESIS (design).
Nothing here was run on speech; the only execution is the synthetic-fixture
prototype in §6 (declared non-evidence for speech).

## Verdict

Feasible as an **extension of the existing probe machinery**, not as a new
recognizer. Every ingredient already exists and is partly calibrated:
the trait table (`upbn/phonetics_v2.py`, 87-D explicit traits), the pinned
XLS-R frontend + collapsed-ID CTC localization + span-pooled hidden states
(ka/kab probes), closed-form ridge/LDA heads, STIT calibration cells
(`stit.phonetics.calibrate`, `stit.contrast.validate`, `stit.recognition`),
and the codec round-trip tier. What is missing is (a) a generalized token
extractor that emits trait labels for *any* segment instead of one contrast,
(b) one new trait bit (gemination), (c) validity-mask + abstention logic, and
(d) per-trait calibration receipts on LAN artifacts. A shared multi-label
head buys host-held-out transfer tests and one calibration surface; it does
not buy a new capability claim. Prefer extending probes; state plainly:
**no new backbone, no fine-tuned recognizer is justified by current evidence**
(§4, proposals P1–P5).

## Corrections to the task premises (verified in source)

1. **ka probes are not in `experiments/r9/next/ka_*.py`** (no such files;
   `ls experiments/r9/next/` shows none). They live in
   `reviews/20261225_phonetic/ka_*.py` (21 files) plus the production
   Kabyle lineage in `runtime/probe/kab_probe.py`. All §1 cites use the real paths.
2. **There is no nasalization-probe design "§69d" in EOS_TAXONOMY.**
   `reviews/20261226_macwindow/EOS_TAXONOMY.md` §4.3 (line 482) is "Traps both
   candidates must survive" for EOS heads; grep for `69d`/nasal in that file
   returns nothing. §69d exists only as an *unexecuted option* recorded at the
   end of `reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md:93-94`:
   "A future §69d measurer iteration (peak-window features around the CTC
   peak instead of viterbi spans) is recorded as an option, not executed."
   The §69/69b/69c/D1 nasal story is in `docs/SUPERVISED_TRACK.md` §§69–70
   and `reviews/20261223_night/D1_RECEIPT.md` (§1.4 below).
3. **`phonetics_v2` is 87-D, not 69-D.** The docstring says "69-D"
   (`upbn/phonetics_v2.py:1`) but `FEATURE_DIM == 87` at runtime (verified by
   execution): `_MOD_FLAGS` is built from the sorted union of spacing +
   combining modifier names (`:154`), so the dimension grew with the tables.
   Traits are **explicit**, not implicit in symbols (§2.1) — with one real
   gap: gemination (§2.2).
4. **Local STIT ≠ UPB pin, but the modules read here are identical.**
   UPB pin: `8b9631f3df872982909d914f60b2b949442844ff` (`docs/PINS.md:14`).
   Local checkout `~/source/personal/mynah-stit` HEAD `43b1e8c0…` differs by
   exactly one experimental addition (`18cb172 Add experimental multi-leg CTC
   completeness scorer`: `src/stit/ctc_completeness.py` + 6 lines in
   `capabilities.py`; `git diff --stat` verified). `recognition.py`,
   `phonetics.py`, `acoustic.py`, `prompt_quality.py`, `contrast.py`,
   `dsp_features.py`, `latents.py` are byte-identical between pin and local
   HEAD. Pin not changed (not this task's call).

---

## 1. Inventory — what exists

### 1.1 Georgian (ka) domain probes — `reviews/20261225_phonetic/`

Common pipeline (all files below): pinned recognizer
`facebook/wav2vec2-xlsr-53-espeak-cv-ft` @ `2c733782da5604684829819a5eb744c193fe9398`
recipited in `floor_v1.json` (pin short form `2c73378`, `docs/PINS.md:21`),
used **only for span localization** with collapsed IDs (ejectives→plain
twins); the measurer is a linear probe on SSL hidden states. Honest name per
Neon2 Q5 (`MEASURER_NOTE.md:3-6`): "CTC-localized SSL probe", not
recognizer-independent.

| file | inputs → outputs | calibration status | known limits (quoted) |
|---|---|---|---|
| `ka_gate.py` | FLEURS ka_ge TSVs → census + hash-pinned donor slice JSON. Deterministic Mkhedruli letter→IPA route (`LETTER2IPA`, `:23-29`), **not** claimed MIT-frontend output | Census MEASURED: 16,519 ejective tokens / 2,879 rows (tʼ 5753, kʼ 2842, pʼ 2652, tsʼ 2645, qʼ 2253, tʃʼ 374); donor slice 1,500 rows | Limitations recorded in-file (`:138-145`): "FLEURS ka_ge exposes no speaker id: donor/eval split is by id-hash holdout + gender counts, NOT speaker-disjoint"; IPA is a letter route, receipt owed before training |
| `ka_floor.py` | receipt `eval` rows (100, ejective-bearing) → strict PER, collapse-PER, representability | **PER leg void**: `representable_ejectives` all `false` (vocab has no ʼ tokens); strict measurable 0/100 rows, `per: null`; collapse-PER 0.583 (6273 err/10764 ref), labelled "NOT the prereg floor" (`floor_v1.json`) | Prereg §9.1 STOP (>0.40) recorded, no gate weakened. Collapse-PER is diagnostic only |
| `ka_probe_extract.py` | ka audio + hull manifest (it/es/cs plain stops) → token JSONL: span frames/samples, hidden-state means layers 8/12/16/20 over span±1 (`:125`, `:183-186`), 6 acoustic features, context class | Extraction machinery; targets pʼ tʼ kʼ / pʰ tʰ kʰ / b d ɡ at 3 places (`EJ/ASP/VOI/PLACE`, `:43-47`) | Spans median 20 ms = **1 frame** (`MEASURER_NOTE.md:30-34`): acoustic battery on 1-frame spans "uninformative (AUC ~0.51–0.72)"; h16 window (±1 frame = 60 ms) "remains local but coarse" |
| `ka_probe_validate.py` | tokens → binary EJ-vs-ASP, EJ-vs-VOI cells; hull FA; place identity; cross-place (train lab+cor → test vel). Ridge (lam=10), train-Youden threshold, utterance-cluster bootstrap | **Binary form falsified by its own control**: "aspiration shortcut CONFIRMED (hull FA 0.86–0.93, cross-place AUC 0.065 inverted)" (`MEASURER_NOTE.md:10-12`) | Lesson carried into §3: a binary marked-vs-one-twin head learns the *absence of the twin's mark*, not the trait |
| `ka_probe_multiclass.py` | tokens → per-place EJ-vs-{ASP, VOI, HULL same-place}, dev-calibrated threshold (FA_ASP≤.05), sentence-disjoint tri-split | Real-test AUC lab .988 / cor .924 / vel .997; BA .955/.851/.971 (`probe_multiclass_v3.json`; h16) | Sentence-disjoint only (filename hash); speaker-generalization UNVERIFIED (`MEASURER_NOTE.md:41-46`) |
| `ka_probe_codec.py` | real tokens + Mimi round-trip tokens (`rt_audio_capture.py`: encode→decode on worker) → per-place probes trained REAL, tested RT; gates: RT AUC-lo ≥0.80, BA ≥0.75, FA_ASP ≤0.15 (`:9-10`) | **Coronal FAILS codec tier**: lab AUC .889 lo .831 BA .834 FA_ASP .107; vel AUC .981 lo .965 BA .933; **cor AUC .818 lo .754 BA .699** (`probe_codec_v1.json` h16 cor `auc_lo95_boot 0.754337…`; `MEASURER_NOTE.md:17-21`). Pooled real+RT training: lab FA_ASP .107→.036, cor unchanged (`probe_fixes_v1.json`) | Codec tier is binding: real-tier passes do not promote. RT hull FA at frozen thresholds still owed then |
| `ka_probe_domain.py` | RT tokens + TTS-domain tokens (PT/DE generations) → domain-adapted probe | Real-trained probes fail on generated audio: "TTS FA lab .40 / cor .18 / vel .79" (docstring `:3-5`) | Acquisition readout happens on generated audio, so the measurer must be re-calibrated per domain tier; real calibration alone does not transfer (cf. M3 REAL→GEN collapse, §3) |

Claim ceiling at receipt time (`MEASURER_NOTE.md:38-46`, still the honest
ceiling until the three owed items land): "Marking-level separation of
ejectives from same-corpus twins (sentence-disjoint) is supported for
lab/vel; coronal is borderline at codec tier. Cross-corpus hull validity
and speaker-generalization are UNVERIFIED." Place identity among ejectives
99.4% (h16): "place is separable; laryngeal mark is the hard axis" (`:35-36`).

### 1.2 Tamil / Amharic floor failures (recognizer PER legs)

Floors fail closed (quoted, `reviews/20261225_phonetic/SELECTION.md:22-23`):

> "Floors fail closed: >0.30 UNCALIBRATED, >0.40 INVALID. Tamil (.479) and
> Amharic (.483) are stated, not bypassed"

- Tamil: "Tamil recogniser floor .479 > .40 INVALID_EVALUATOR, 0 retroflex
  phones emitted" (`SELECTION.md:160`); status TRAINING OFF, probe-only
  (`:36`). The Tamil retroflex *probes* are VALIDATED (ʈ|t, ɖ|d, ɻ|r, ɭ|l
  cells, AUC .938–.999, `docs/STIT_CAPABILITY_MATRIX.md` §1) — the standing
  precedent that **marking-probe validity does not rescue a dead PER floor
  and does not license training gates**.
- Amharic: "Blocker: ZS1 floor .483 > .40 INVALID; recogniser cannot gate
  PER" (`SELECTION.md:154`); ejective data best available (51.5 h, 493
  verified speaker-disjoint speakers) but DEFERRED until recognizer fixed
  (`:35`). For a trait head this is the best *calibration* pool (true
  speaker-disjoint splits exist), blocked only on the PER leg it doesn't need.

### 1.3 Kabyle probes — `runtime/probe/kab_probe.py` (production lineage)

Inputs: train/eval JSONL with audio + IPA + `ipa_flags`. Outputs:
`calibration.json`, per-pair `probe_<m>_<p>_L12.npz`, held-out token JSONL in
`contrast-validate` format, `recogniser_cells.json` (descriptive, UNSUPPORTED).
Method: wav2vec2-xlsr-53-espeak-cv-ft hidden **layer 12 fixed in advance**,
centre ±1 frame (60 ms), LDA (lam 1.0) on training speakers only; timing by
CTC Viterbi of expected phones with emphatics aligned as plain twins, or
label-independent NEUTRAL groups (`ħ χ ʕ ʁ → h`, `q → k`, `:55`) so token
position cannot depend on the label. Pairs: ħ|h, ħ|χ, ʕ|ħ, ʕ|ʁ, tˤ|t, ðˤ|ð,
sˤ|s, zˤ|z, q|k (`:47-48`). Validated cells (held-out speakers, AUC .928–1.0;
tˤ|t REJECTED) are tabulated in `docs/STIT_CAPABILITY_MATRIX.md` §1.
Limits that matter for a trait head: (a) eligibility is flag-gated —
rule-derived twins (`spirant_rule` t/k/ð) are marked, not silently trusted
(`:15-17`, `:133-143`); this is the existing G2P label-noise hygiene to reuse;
(b) pooled cells can be position-confounded (ʕ|ʁ pooled REJECTED, per-context
validated) — calibration must be per-context, never pooled-blind.

### 1.4 PT nasalization §69 family (the "§69d" reference, corrected)

- §69 (lv60 CTC contrastive) and §69b (L12 segment-mean LDA, held-out AUC
  **0.529**, gate ≥0.80 FAILED) both read INCONCLUSIVE-measurer
  (`reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md:17-48`).
- §69c sweep {L6…L20}×{mean, centre3}: no front-end locked (AUC max .579) —
  **but** corrigendum S69-04 traces both failures to a consumer-side Viterbi
  state-encoding bug (`s == 2j+1` vs STIT phone-index convention); verdicts
  stand as no-claims, reasons superseded (`ACOUSTIC_LEG_RECEIPT.md:3-8`).
- D1 rerun with the fix (`reviews/20261223_night/D1_RECEIPT.md`): every layer
  AUC .926–.960 speaker-disjoint; locked front-end = **layer 6, mean** (lowest
  passing); buggy-replica output dict-equal to the original (attribution
  exact). **But** steered-cell scoring still INCONCLUSIVE-measurer-calibration:
  G_ac=+5.13, sign 6/8, `anchor_in_real_iqr = False` — synthetic anchors sit
  outside the held-out real score distribution. Per-pair coverage thin: only
  ɐ clears n≥30 held (171). 1-frame spans remain (peakiness is real).
- §69d (peak-window features around the CTC peak) = recorded option only
  (§0 correction 2). It is the natural registered alternative front-end for
  traits whose cue is wider than 1 frame (nasalization, gemination), not a
  validated design.

Lesson for §2: layer choice is trait-dependent (nasal locks at L6, ka
ejective at h16, kabyle prespecified L12) → the head needs per-trait layer
selection on dev real speech, lowest-passing-layer rule, pre-registered.

### 1.5 STIT instruments (local checkout read; pin-identical per §0.4)

| module | inputs → outputs | calibration status / limits |
|---|---|---|
| `stit.recognition` (`recognition.py`, schema `stit.recognition/0`, EXPERIMENTAL) | Runner-written JSON per file (phones, times, confidence, recogniser identity) → `phone_content` v2 measures (content_dist/missing, first_phone_bad, extra_material, per, gross_content, last_phone_missing, prompt_leak) + `@chance` controls | STIT never runs a recogniser (`:3`). Believed only where calibrated on REAL speech of that language (`:22-24`); phones the inventory cannot emit are UNSUPPORTED via `unemittable()` (`:311-322`), never evidence of absence. `calibrate()` (`:380`) = clean_fp + chance-gap cells per language |
| `stit.phonetics` (`phonetics.py`) | Expected IPA + recognised IPA → per-feature recall/FA/J cells; `calibrate()` USABLE iff recall ≥0.7 and J ≥0.5 on ≥30 marked real tokens (`:175-207`) | FEATURES covers 11 predicates only: length, aspiration, ejective, implosive, click, retroflex, nasal_vowel, raised_r, front_rounded, open_mid, affricate (`:39-51`). **No voicing, place, manner, or gemination predicate** (geminate `tt` is collapsed to `tː` in `segment()`, `:96-97`). Aspiration measured UNRELIABLE (0/45 hi, 0/46 zu kept) per capability matrix §2 |
| `stit.acoustic` (`acoustic.py`) | Waveform → clip-level energy measures (active_s_est, SNR_est, clip_frac, lead/trail…) | EXPERIMENTAL; energy estimates, explicitly not VAD/listening (`:18-21`). No segmental trait content — QC/screening tier only |
| `stit.prompt_quality` | Waveform window (default first 5 s) → level/activity measures; `screen()` reference-relative INVESTIGATE notes | "No threshold, no verdict" by design (`:22-26`); licence field in extractor: MIT (STIT code), weights none (`prompt_quality.py:94-95`). QC tier for calibration pools, not a trait instrument |
| `stit.contrast` (`contrast.py`) | Cue tokens `{cls, value, word, corpus, context}` → validation cells: real_speech AUC-lo (word bootstrap), wrong_label permutation null (pooled cell rejected if null mean >.5), unseen_word, unseen_corpus; then paired compare | This is the reusable validation harness any trait cue must pass; per-context cells mandatory (pooled confound rejection built in) |
| `stit.dsp_features` | Waveform → frame tracks: RMS/band levels, LPC formants with per-frame reliability | Single-ceiling LPC v1; formants are estimates. Candidate cue source for vowel height/backness and tone-adjacent measures where SSL spans are 1-frame |
| `stit.latents` | safetensors header only → integrity facts (shape, frame count vs duration×rate) | Integrity, no readout. Not a recognizer input |
| `examples/runners/hidden_state_probe_runner.py` + `case:tamil-retroflex-probe` | Manifest + probe weights → contrast tokens / calibration cells | EXPERIMENTAL runner in STIT; the Tamil retroflex cells are the IN_STIT precedent for exactly the probe→cell path a trait head would reuse |

### 1.6 Mimi codec latents in UPB

- Trainer side: `make_model` builds model+Mimi from the pocket tree
  (`upbn/train.py:320`); Mimi is frozen (`:498-499`); training targets are
  cached latents via `cache_audio_rows(mimi=mimi, …)` (`:466`) imported from
  `train_cpe_distill` (pocket tree — **not present in this Mac checkout**,
  NOT verified locally beyond the import sites in `upbn/train.py`,
  `acquire3.py:491,596`, etc.). Codec runs at 12.5 fps (80 ms/frame) per
  records (`COMPOSITIONAL_DESIGN.md` §5; `ATLAS.md`).
- Recognizer side: **no UPB code probes Mimi latents for segment traits.**
  The only recognizer-side codec use is round-trip *audio* (Mimi
  encode→decode→wav) re-scored by the XLS-R probes (`rt_audio_capture.py`,
  ka codec tier §1.1). EOS screens tap generated-side Z/L12/L20 latents
  (`experiments/r9/next/residual_head_screen.py`) — model-internal
  trajectories, not an acoustic recognizer for arbitrary audio.
- Implication: a Mimi-latent trait head would be new extraction code
  (mimi.encode on real/RT/generated audio @12.5 fps). At 80 ms/frame a stop
  burst+ejective release occupies 1–2 frames; the ka coronal codec-tier
  failure (lo .754 through *decode+re-encode at XLS-R*) predicts the fast
  laryngeal cues are the first thing a 12.5 fps representation loses. Mimi
  latents are a second view at best (§4, P2), never the primary front-end.

### 1.7 Existing single-trait coverage (summary of §1.1–1.5 + capability matrix)

| trait (phonetics_v2 name) | existing instrument | status |
|---|---|---|
| ejective (`ejective`) | ka per-place probes (3 places, stops) | real tier PASS lab/vel, cor borderline; codec tier cor FAIL (lo .754) |
| aspirated (`aspirated`) | recognizer feature (STIT) | UNAVAILABLE: recogniser never emits ʰ on real speech; VOT extractor design-only (matrix §2) |
| pharyngealized (`pharyngealized`, ˤ) | kab probes sˤ| s, zˤ|z, ðˤ|ð (+tˤ REJECTED) | VALIDATED per context (AUC .928–.976) |
| place uvular vs velar (`place_uvular/velar`) | kab q|k probe; ka place-identity 99.4% (EJ only) | probe VALIDATED (q|k); general place readout = identity-among-EJ only |
| retroflex (`place_retroflex`) | Tamil probes ʈ|t ɖ|d ɳ|n(REJECTED) ɻ|r ɭ|l | VALIDATED per context; PER floor .479 INVALID blocks training gates, not probes |
| nasalized (`nasalized`) | PT §69c/D1 LDA (L6 locked); FR recognizer cells .90/.01 doc-only | real AUC .926–.960 (ɐ pair only gated); anchor-IQR gate FAIL → INCONCLUSIVE-measurer-calibration |
| voiced (`voiced`) | Beja stop-voicing DSP evaluators (AUC .875/.948 real, 2 speakers); frame localizer | PARTIAL (matrix §2); strongest feature not stop-specific (C18) |
| long / half_long (`long`) | Czech recognizer length .73/.01; Beja CTC margin AUC .718 (below .75 bar) | PARTIAL per language; UNRELIABLE in it/lg/yo/hi/ha/et/nl/de/en |
| geminate (`geminate` — absent, §2.2) | Stage-V gap cue rejected (label-induced .57 class-blind); B08 all spans 1-frame | UNAVAILABLE as localizer; Kabyle labelled geminates = cheapest calibration set (matrix §2) |
| tone (`tone_start/end`) | Yoruba F0 H|L AUC .78, M|L .59 | PARTIAL group-level; M|L not usable |
| labialized (`labialized`) | Shona centroid cue AUC .815 pooled | EXISTS_UNCALIBRATED (no held-out speaker control) |
| manner (stop/fricative/affricate/…) | recognizer symbols + affricate feature | PARTIAL; no dedicated calibrated manner probes |

---

## 2. Design — factorized articulatory head (extend probes, no new recognizer)

### 2.1 Trait table: already explicit (one addition owed)

`upbn/phonetics_v2.py` provides the supervision table verbatim:
`BASES` (105 base symbols, `:94-152`) each mapped to place (11 values,
multi-label capable: `place.split("+")`, `:87`), manner (10 values, `:78-81`),
voice (0/1); vowels to height (7), backness (3), round. Modifiers:
`SPACING_MODIFIERS` (`:27-41`: long, half_long, aspirated, breathy,
labialized, palatalized, velarized, pharyngealized ×2 forms, rhotic,
prenasalized, ejective, lateral_release) and `COMBINING` (`:43-72`:
nasalized, syllabic, devoiced, voiced_diacritic, tone_high/low/mid/
falling/rising, …). Tone levels Chao 1–5 → `tone_start_k/tone_end_k`
(`:395-397`). `segment_feature_vector(seg, version=2)` (`:321-398`) is the
exact function the trainer consumes (`upbn/encoder.py:407`), so recognizer
supervision and generator conditioning share one trait semantics — no
second phonetic theory to reconcile. `unknown_symbol` bit exists (`:338-339`):
unmapped G2P output is representable in-labels and must be excluded/abstained,
never coerced.

**Cost of the explicit table: ~zero for 25 of 26 traits** (enumeration +
tests). The one gap:

### 2.2 Gemination is not in the table

Verified by execution: `segment_feature_vector('tt', version=2)` sets
neither `long` nor any quantity bit (two bases, no ː mark); `'tː'` sets
`long`. STIT's `phonetics.segment()` instead collapses `tt → tː` (`:96-97`),
so the two codebases *disagree* on geminate notation. Fix costed: one
derived bit `geminate` = doubled identical base in the segment string
(utterance-level, before segmentation), exactly as the §6 prototype wrapper
does, plus an inventory audit of which pools write geminates doubled
(it) vs ː-marked vs rearticulated. Until that audit receipts, geminate
labels are NOT_MEASURED — do not silently read `long` as geminate.

### 2.3 Architecture (all components reused; new code is glue)

```
audio (real | RT | generated)
  └─ pinned XLS-R-53-espeak-cv-ft @2c73378 (frozen, worker-resident)
       ├─ CTC logits ── collapsed/NEUTRAL ids ── Viterbi (stit.ctc_tail,
       │                phone-index convention post-S69-04) ── spans
       └─ hidden states per layer ── span±1 mean pool (60 ms)
            [registered alternative: §69d peak-window ±2..3 frames]
  └─ DSP tracks (stit.dsp_features): duration, F0, formants, VOT-ish cues
       └─ per-trait ridge/LDA heads (closed form; ka lam=10 / kab LDA)
            └─ per-trait dev thresholds (real speech only)
                 └─ validity-mask projection + abstention (§2.5)
                      └─ trait tokens → STIT contrast/calibration cells
```

- **Front-end**: pinned snapshot only. Layer selected per trait on dev real
  speech (lowest passing layer rule, §69c precedent; ka h16 and PT L6 differ,
  so a single locked layer for all traits is a known-wrong simplification).
  Layers {6,8,12,16,20} sweep is the ka/§69c candidate set; selection blind
  to generated cells.
- **Localization**: collapsed/NEUTRAL ID alignment (ka `COLLAPSE`, kab
  `NEUTRAL`) — the recognizer decides *where*, never the class. Label-dependent
  alignment is forbidden (it leaks the answer into the span).
- **Heads**: one ridge per trait bit (multi-label; place/manner are
  multi-label in the table, e.g. ɕ postalveolar+palatal, w bilabial+velar).
  Multi-class softmax over segments is rejected: it cannot emit unattested
  combinations, which is the entire point of an open-inventory head.
- **Second view (optional, P2)**: Mimi-encoded latents @12.5 fps as an
  auxiliary feature block, admitted only if it lifts a *failed* trait's
  codec-tier cell without breaking its real tier. Default off.

### 2.4 Identifiability — traits are not independent, and not all are span-readable

| trait group | dependence / confound | readable from 1-frame span±1? |
|---|---|---|
| ejective vs aspirated vs voiced (laryngeal trio) | Mutually exclusive on a stop; ejective ≈ −aspirated acoustically (closed glottis). Binary heads shortcut (measured). Aspirated needs post-burst interval (VOT, 30–80 ms) wider than the span | Partially: ejective YES at lab/vel (ka), cor FAILS codec tier; aspiration NO reliable span feature today (VOT extractor unbuilt, matrix §2) → needs peak-window/post-burst features |
| place (11) | Colours neighbouring vowels (kab W1 window exists for this); dual-place bases break single-label softmax | Yes among stops (ka EJ place 99.4%); fricative place (ʃ~s~ʂ) untested as readout |
| manner (10) | Affricate = stop+fricative sequence (tie-bar parse collapses to affricate in table, `:358-360`); untied `tʼs` unions manners | Stop/fricative/nasal likely; affricate-vs-sequence is a segmentation question, not a head question |
| pharyngealized (ˤ) | Secondary articulation spread to adjacent vowels; pooled cells position-confounded (ʕ|ʁ) | Yes per-context (kab); needs neighbour-window features (W1) — span-only head will under-read |
| nasalized (vowel) | Confounded with vowel quality (ɐ centralization) and nasal-coda coarticulation (Neon §69 critique); ũ vocab collision (lv60 ids 191/374) | L6 peak frame AUC .93–.96 on ɐ pair only; cross-vowel generalization UNPROVEN (§70 blocked) |
| voiced | Closure voicing + burst; energy feature not stop-specific (C18) | DSP evaluators PARTIAL; SSL head untested as calibrated readout |
| long / geminate | Duration of closure/vowel — CTC spans are 1-frame peaks, so span-mean features *cannot* carry duration by construction | **No** — needs duration cue (alignment-free or peak-window width); B08 precedent: all Italian spans 1 frame |
| tone (start/end) | F0 trajectory over the vowel, speaker-normalized | **No** (peak frame ≠ contour); F0 DSP tier (yo H|L .78 precedent) |
| vowel height/back/round | Formant structure; height_ge_* is ordinal in table | DSP LPC formants candidate; SSL untested |
| sibilant, rhotic, lateral_release, breathy, creaky, prenasalized, labial-/palatal-/velar-ized | Secondary articulations; each needs its own minimal-pair calibration pool | Unknown per trait — this is what the calibration receipts (§5) are for |

Output-space constraint follows: predict trait *groups* with shared
threshold/abstention logic (laryngeal trio as one 3-way decision over
{plain, aspirated, ejective, voiced} per place is the ka multiclass form,
generalized), not 26 independent coin flips.

### 2.5 Validity mask + abstention

- **Mask source**: attested trait vectors from approved pool inventories
  (segment strings actually present in receipted pools), per language +
  a universal phonetic-validity layer generated from `BASES` × modifier
  combinatorics with hard constraints (ejective⇒voiceless obstruent;
  aspirated⇒obstruent; nasalized-vowel⇒vowel; place exactly ≥1 for
  consonants…). Two masks, two reports — a projection onto the *language*
  mask that changes a trait is a finding, not a correction.
- **Projection is graded, not exact**: nearest valid vector under
  per-trait-weighted Hamming; distance > τ_group, or any trait score inside
  its margin band, → abstain that trait (not the whole segment unless place
  abstains). The §6 prototype demonstrates why: independent per-trait
  thresholds put 100% of synthetic predictions off exact-mask (mean Hamming
  5.55/26) — exact-match enforcement would abstain everything. (Synthetic
  demonstration of the logic flaw, not a speech measurement.)
- **Abstention reporting**: coverage per trait + Manski bounds (abstained
  counted as both marked and plain) on every rate, `iv_table.py` precedent.
  A rate without its abstention bound is not quotable.

### 2.6 Label noise from G2P/frontends

Labels come from frontend IPA, which is "what the system was told", not
ground truth (`stit.recognition:18-21`). Mitigations already in-tree, all
mandatory: (a) `unknown_symbol` segments excluded from training, counted
(`phonetics_v2:338`); (b) frontend flags gate eligibility, rule-derived
twins marked (`kab_probe.eligible`, §1.3); (c) letter-route ka labels are a
recorded non-MIT route — usable for probe calibration receipts, flagged as
provenance debt, never silently upgraded (AGENTS IPA-provenance rule);
(d) per-language label-tokenization audit before calibration (ũ-type
collisions, lv60 191/374 precedent from D1); (e) STIT `wrong_label`
permutation null per cell — a cell whose null mean >0.5 is confounded and
stays rejected regardless of AUC.

---

## 3. Reuse-vs-new analysis

| capability | reuse (exists) | new work owed | verdict |
|---|---|---|---|
| Token extraction (span + hidden states) | `ka_probe_extract.py` (generalizable: replace EJ/ASP/VOI target list with phonetics_v2 trait filter), `kab_probe.py`, STIT `hidden_state_probe_runner.py` | Generalize target selection to "any segment with ≥N tokens of traits T"; emit trait-vector label per token | **REUSE + generalize** (P1) |
| Head fitting | ridge lam=10 (ka), LDA lam=1.0 (kab/§69b), Youden thresholds, cluster bootstrap — all in-tree | Multi-label loop over trait bits; per-trait layer selection | **REUSE** |
| Calibration/validation cells | `stit.contrast.validate` (real_speech lo, wrong_label null, unseen_word/corpus), `stit.phonetics.calibrate` (recall/J bars), `stit.calibration` registry format, `stit.recognition.calibrate` | Per-(trait × language × context) cell receipts on real pools | **REUSE** |
| Codec tier | `rt_audio_capture.py` + `ka_probe_codec.py` pattern (train real → test RT, frozen thresholds) | Run per trait; Mimi-latent variant only as P2 experiment | **REUSE** |
| Hull/TTS false-alarm tiers | `ka_probe_domain.py`, `tts_fa.py` patterns; hull plain-stop token sets | Per-trait negative sets (same-place plain, other-language plain, generated plain) | **REUSE** |
| Trait table | `phonetics_v2.segment_feature_vector(v2)` (87-D) | `geminate` bit + inventory audit (§2.2); ũ-style collision audit per pool | **REUSE + 1 bit** |
| Validity mask / abstention | `iv_table.py` bounds logic; STIT ABSTAINED status plumbing | Mask builder + graded projection (new, ~100 lines, prototype in §6) | **NEW (small)** |
| Speaker-disjoint splits | kab speaker-grouped folds; §69c md5(speaker)-split; Amharic 493 verified speakers (pool metadata) | ka FLEURS: SV pseudo-speaker audit owed (MEASURER_NOTE items 1–3); until then ceiling stays sentence-disjoint | **REUSE + audit owed** |
| Duration/tone/formant cues for geminate/tone/vowels | `stit.dsp_features` (LPC), yo F0 precedent, Beja duration evaluators | Per-trait DSP cue definitions + STIT contrast validation | **NEW cues, validated via REUSE harness (P4)** |
| Fine-tuned multi-task recognizer | — | Full training + licence/data audit; breaks every frozen-probe calibration precedent; domain-collapse precedents (M3 REAL→GEN below chance) | **REJECT now (P3)** |

What a shared trait head adds over per-contrast probes: (1) one extraction
pass serves all traits (probes re-extract per contrast today); (2)
host-held-out cells become routine (train trait on places/langs A, test on
B) — the compositionality falsifier the per-contrast probes approximate
ad hoc (ka cross-place); (3) cross-trait consistency becomes measurable
(mask violations = measurer or generation defects, distinguishable);
(4) calibration debt is visible in one registry instead of per-probe JSONs.
What it does **not** add: segment identity claims. Every receipt above is
marking-level ("modifier detection, not consonant identity", `iv_table`
docstring; ledger NDR-02). Identity requires the joint leg (recognizer
PER or identity rule) which is exactly what is INVALID for ta/am/ka today.

---

## 4. Per-proposal table (Task-B style)

| # | proposal | builds on | new code / data | first falsifier (pre-registered cell) | verdict |
|---|---|---|---|---|---|
| P1 | Generalized trait-token extractor + multi-label ridge head on pinned XLS-R, per-trait layer selection, STIT cells | ka/kab extractors+heads, phonetics_v2, stit.contrast/calibration | Trait-filter generalization; mask/abstention (§2.5); geminate bit | Host-held-out coronal ejective codec tier (lo ≥.80, BA ≥.75) — the standing ka failure; if P1 cannot pass where the binary probe failed, stop | **GO to preregistration** (LAN CPU extraction; §5 artifacts) |
| P2 | Mimi-latent (@12.5 fps) trait head as second view | Trainer Mimi (frozen); RT capture pattern | mimi.encode extraction path (new); alignment of 80 ms frames to segments | Any fast laryngeal trait (ejective coronal) codec tier vs P1 — predicts fail at 1–2 frames/segment | **HOLD** — experiment only behind P1 failure, never primary |
| P3 | Fine-tune XLS-R CTC with trait-auxiliary loss (new recognizer) | Pinned snapshot weights | Training pipeline, data/licence audit (companion components), re-calibration of everything | Domain tier: real-calibrated head must survive RT + generated tiers (M3 collapse precedent) | **REJECT now** — unjustified cost/risk at current evidence; revisit only if P1+P4 plateau |
| P4 | DSP cue battery for span-blind traits (VOT aspiration post-burst, F0 tone, closure duration geminate, LPC vowel quality) | `stit.dsp_features`, `stit.contrast.validate`, Beja/yo precedents | Cue definitions per trait; peak-window (§69d) variants registered as alternatives | Each cue: real_speech AUC-lo + wrong_label null per context (STIT harness, unchanged gates) | **GO in parallel with P1** for aspiration/geminate/tone only |
| P5 | Blind human A/B listening as dispute backstop | §69c candidate-of-record; listening-pack rules (AGENTS) | Owner labelling sessions (pending, not queued) | n/a — gold standard, not a gate | **HOLD pending owner** — already the recorded path for §69 disputes |

Explicit preference: **extend probes (P1+P4). No new big recognizer (P3).**

---

## 5. Controls design (binding for any P1/P4 preregistration)

1. **Speaker-disjoint, truly.** Splits by real speaker id where the pool has
   one (Amharic snapwre 493 verified; Tamil CV17; Kabyle CV17). FLEURS ka
   has no speaker id: ceiling stays **sentence-disjoint PROVISIONAL** until
   the owed SV pseudo-speaker audit (`MEASURER_NOTE.md` items 1–3) upgrades
   it. Never report a ka cell with a speaker-disjoint claim today.
2. **Language-held-out.** Calibrate trait cells in language A pools; test
   transfer in B with B-real calibration first (§70 amendment: never
   calibrate the measurer in B on the model's own B generations — circular).
   A trait cell is quoted per (trait × language); no pooling across languages
   without a per-language cell beside it.
3. **Host-held-out (trait seen, host unseen).** Train ejective head on
   lab+vel hosts, test on coronal (ka `cross_place` cell generalized);
   train pharyngealization on sibilants, test on stops; nasalized on ɐ,
   test on other vowels (the unproven §69→§70 step). Report AUC + FA with
   abstention bounds. The binary ka cross-place AUC 0.065 (inverted) is the
   standing falsifier: a trait head that shortcuts will invert here.
4. **Codec round-trip tier beside every real tier.** Train/threshold on
   REAL dev, freeze, test on Mimi RT. Gates proposed (ka codec tier,
   unchanged): AUC-lo(bootstrap) ≥0.80, BA ≥0.75, twin FA ≤0.15. Coronal
   ejective lo .754 is the current failure this tier exists to catch; a
   real-tier pass promotes nothing.
5. **Domain tiers for generated audio.** Before scoring any candidate,
   measure the head's FA on generated *plain* twins (TTS-domain baseline,
   `ka_probe_domain` pattern: real-trained FA lab .40/cor .18/vel .79 —
   that probe was correctly not used as a gate). Generated-domain cells are
   descriptive until a domain-adapted head passes RT+hull tiers.
6. **Shortcut controls (mandatory negative sets, same-place):**
   aspirated twins for ejective, voiced twins, other-language plain stops
   (hull), **all contexts** not only primary — ka hull FA all-contexts
   0.41–0.47 vs primary-context 0.125–0.182 (n=26) is the lesson: primary-only
   FA is underpowered and optimistic. Plus STIT wrong-label permutation null
   and unseen-word cells per trait.
7. **Abstention with coverage.** Margin bands per trait (dev-set), mask
   distance per §2.5, coverage printed beside every recall/FA, Manski bounds
   on rates. Abstained tokens stay in denominators (STIT ABSTAINED plumbing).
8. **Calibration on human real speech only — never on judged outputs.**
   Thresholds, layer selection, and cell verdicts derive from real pools.
   Generated/RT/judged audio is test-only. Any threshold tuned on generated
   audio voids the cell (circularity; §70 amendment precedent).
9. **Per-context cells, never pooled-blind** (ʕ|ʁ pooled REJECTED / per-context
   validated; STIT contrast null-mean rule enforces this mechanically).

### LAN artifacts P1 needs (exact; none present on this Mac)

| artifact | exists where | gap to close on LAN |
|---|---|---|
| Pinned recognizer snapshot `2c73378…` + vocab | worker 1 (PINS:21) | none — fingerprint-verify on use |
| ka token extraction (h8/12/16/20, span±1) | worker receipts (`probe_multiclass_v3.json` etc. mirrored in `reviews/20261225_phonetic/`) | token JSONL itself is worker-side; re-extraction or retrieval receipted by hash |
| Generalized trait extractor (P1 code) | prototype logic in §6 only | implement from `ka_probe_extract.py` generalization; CPU/GPU extraction pass per pool (ka extractor docstring: "GPU intended (cuda if available else cpu)") — cost metered on LAN, not estimated here |
| RT audio + RT tokens (ka) | `rt_audio_capture.py` pattern ran on worker (probe_codec receipts) | per-trait RT cells beyond ejectives |
| Amharic real pool (speaker ids, 51.5 h) | snapwre on worker (SELECTION §3.1) | route draft receipt (`reviews/20261226_macwindow/AMHARIC_ROUTE_DRAFT.md`) + census gate before freeze |
| Tamil CV17 retroflex tokens | worker B registries (matrix §1) | reuse as-is for retroflex-place cells |
| Hull plain-stop token sets (it/es/cs + generated PT/DE) | `ka_probe_extract` hull branch; `tts_fa.py` | RT-hull singleton stops (capture queued at receipt time) |

---

## 6. Prototype (CPU, local synthetic fixture — machinery demo, not speech evidence)

`reviews/20261228_archwindow/trait_head_prototype.py` (numpy only, seeded,
no downloads; `--selftest` asserts). Trait labels are read from the real
`phonetics_v2.segment_feature_vector(version=2)` plus the derived
`geminate` bit (§2.2). Acoustic features are synthetic: trait-prototype
directions + speaker offsets + a designed aspiration confound (ejective
direction carries −0.7·aspirated component, §2.4) + noise. Observed run
(2026-12-28, this Mac):

- Self-test PASS (5 groups): trait-table reads (pʼ, tˤ, ɐ̃, t͡sʼ);
  geminate gap in phonetics_v2 confirmed (`tt` → long=0) and wrapper bit=1;
  mask rejects ej+asp+voiced impossible vector, projection lands valid;
  speaker splits disjoint; predictions finite.
- Multi-label ridge, speaker-disjoint test: per-trait AUC .75–.91 across
  19 reported traits (synthetic by construction — proves wiring, not signal).
- Host-held-out ejective (train lab+vel → test coronal twins): AUC .911.
- **Shortcut control replicates the ka mechanism qualitatively**: binary
  EJ-vs-ASP head hull-plain FA **0.444** vs EJ-vs-{ASP,VOI,HULL} negatives
  FA **0.069** (n=72). Same direction as ka (0.86–0.93 → ≤0.10 gate) under a
  designed confound — the control, not the number, is the deliverable.
- Mask: exact-match off-mask rate 1.000, mean Hamming 5.55/26 → graded
  projection required (§2.5); margin abstention trades hull-FA .028→0.0 as
  coverage falls 1.000→0.420.

No real-speech claim is made from this run. It demonstrates that the
P1 code path (trait labels → heads → splits → shortcut control → mask →
abstention) executes on CPU in seconds with local fixtures only.

---

## 7. Licence / compatibility notes (no adoption recommendation)

- **Pinned recognizer** `facebook/wav2vec2-xlsr-53-espeak-cv-ft` @ `2c73378`
  (`docs/PINS.md:21` records name+revision only — **no licence recorded in
  UPB pin records**). Light web fetch 2026-12-28: the HF model card tags
  `License: apache-2.0`. That is the card's claim only; per AGENTS policy the
  component audit (base XLSR-53 weights licence, Common Voice fine-tune data
  terms, espeak table licence) is **NOT verified** here and remains owed
  before any adoption decision beyond the existing pinned use.
- **lv60 snapshot** `ae45363b…` (PT §69/D2 lineage) is a different snapshot
  of the same family; do not conflate its calibration receipts with the
  `2c73378` pin.
- **Mimi / pocket-tts weights**: no licence record found in `docs/PINS.md`
  or `docs/MODEL_REGISTRY.md` during this study — **NOT verified**. P2 is
  gated on that audit regardless of its technical falsifier.
- **STIT code**: extractor licence field states "MIT (STIT, numpy), weights:
  none" (`prompt_quality.py:94-95`) for DSP extractors; other modules carry
  no weights. Reuse of STIT machinery (P1) needs no new weights licence.

## NOT verified

- Any trait readout on real speech (prototype is synthetic-fixture only, §6).
- ka speaker-generalization (FLEURS no speaker_id; SV audit owed) and RT-hull FA.
- Cross-vowel nasalization transfer (§70 unstarted, measurer uncalibrated at anchor tier).
- Geminate trait labels (notation audit owed, §2.2); tone/geminate/vowel-quality runtime readouts.
- Mimi-latent trait readability (P2 falsifier unrun; licence unrecorded).
- Layer rankings beyond the recorded ka h16 / PT L6 / kab prespecified L12 cells.
- `train_cpe_distill.cache_audio_rows` internals (worker/pocket tree, absent on this Mac).
- Worker-side existence/hash of every LAN artifact in §5 (read-only Mac study; no SSH by design).
- HF licence beyond the card tag (§7); base-weights and training-data terms unaudited.
- STIT pin bump (local HEAD +1 experimental file vs pin; judged out of scope, owner call).
- Worker-side STIT/recognizer fingerprints and deployed hashes (zero SSH by design; `docs/PINS.md` quoted, not re-verified on workers).
- `ka_probe_domain` real-trained TTS-FA figures (lab .40/cor .18/vel .79) — quoted from the script docstring, not re-derived from its JSON receipts in this study.
- HF model-card content beyond the `License: apache-2.0` tag (fetch truncated; base XLSR-53 weights and Common Voice ft data terms unaudited, §7).
- STIT test suites (read-only source inspection only; no STIT code executed, no Mac test run) and the full D1b/LOVPO receipts beyond their headers.
- Sibling artifacts in this directory (`JOINT_SUPERVISION_DESIGN.md`, `composer_prototype.py`) — parallel tasks, not reviewed here.

---

*Path: `reviews/20261228_archwindow/ARTICULATORY_RECOGNIZER.md` (+ `trait_head_prototype.py`).*
*Five-line summary: (1) The trait table, pinned XLS-R frontend, probes and STIT calibration already exist; ka coronal codec lo .754 and ta/am floors .479/.483 bound what may be claimed. (2) Design = generalized trait-token extractor + per-trait ridge heads + graded validity mask/abstention, labels from phonetics_v2 (87-D, one geminate bit owed). (3) Prefer extending probes (P1+P4); reject a new fine-tuned recognizer now (P3); Mimi-latent head on hold behind its 12.5 fps falsifier (P2). (4) Controls: speaker/lang/host-held-out cells, codec tier, generated-domain baselines, calibration on human real speech only. (5) CPU prototype on a synthetic fixture passes its self-test and replicates the aspiration-shortcut control qualitatively (hull FA .444→.069); real-speech evidence needs the LAN artifacts in §5.*

## Amendment 2026-12-28 (Neon High — REVISE)

Neon verdict Q3: REVISE (keep P1+P4 strategy, P3 rejection, P2 hold).
Corrections accepted: (1) **Head structure (C5):** laryngeal traits
use ONE grouped decision per place — 4-way {plain, aspirated,
ejective, voiced} (not "3-way", not independent bits); independent
binary ridge remains only for non-exclusive traits (nasalized,
pharyngealized, long/geminate, round, sibilant). §2.3/§2.4 reconciled
to this. (2) **Falsifier reframed (C6):** the coronal codec-tier
failure (lo .754) was the in-place multiclass probe, so host-held-out
must be tested FIRST on REAL audio (lab+vel→cor), decoupling codec
loss from head failure; codec tier is a second, separate leg.
Cheapest LAN falsifier (0 GPU-h, cached features): grouped head on
real ka/kab/ta (+am once aligned), host-held-out + cross-language
(ka↔am) cells, all-context hull FA and generated-plain TTS FA at
frozen real thresholds, h16±1 vs multi-layer/peak-window features.
Drop criterion: host-held-out or cross-lang AUC-lo <0.75, or hull/
TTS-plain FA >0.15 at frozen thresholds → retain per-contrast local
probes + P4 DSP cues only. (3) **Validity mask graded (C7):**
aspirated/breathy sonorants exist (mʰ, nʰ, lʰ…); "aspirated⇒
obstruent" is a soft prior, never a hard constraint. (4) Closed-vocab
dependence stands recorded: frozen XLS-R CTC localizer (ka collapse-
PER .583, 20ms median span) + hand collapse maps bound localization;
TTS-domain FA (.40/.18/.79) needs parent/non-target plain-twin
negatives at frozen real thresholds (no calibration on judged
outputs). See NEON_RECONCILIATION.md.


