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

