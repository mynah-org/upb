# Next phonetic acquisition — ranked, trait-first selection (2026-12-25)

Question (PLAN §0, binding): which *trait/contrast* — not which language —
gives the most new compositional surface per GPU-hour, given a calibrated
measurer or a CPU-buildable one, a licence-clean contrast-dense subset, and
the standing EOS/retention confounds? Whole-language acquisitions that only
re-measure PER at floor (ES pattern) score low however cheap they look.

Selection rules applied (all from records, none invented):
- Novelty is scored against the G1 hull (§1 of ATLAS), not language names:
  modifier axes with 0–2 hosts (ˤ now covered by kab+ar; ejective-on-stops,
  implosive, palatal/labial secondary, click accompaniments, retroflex
  approximant, breathy stops) outrank new hosts of covered axes.
- Pair coverage: a feature learned on one dominant host does not transfer
  (emphatic cliff, PLAN §13.7–13.9). Candidates must offer the trait on ≥3
  hosts/places or explicitly test the confound.
- Instrument discount (2026-12-16 TRAIT inventory, binding logic): a headline
  trait with measurer NONE can return only PER-level INCONCLUSIVE. CPU probe
  builds cost 0 GPU-h and sequence *before* training; they are preconditions,
  not optional extras. Exactly one family has a calibrated joint measurer
  today (ˤ on sibilants); q|k place identity is the second usable leg.
- Floors fail closed: >0.30 UNCALIBRATED, >0.40 INVALID. Tamil (.479) and
  Amharic (.483) are stated, not bypassed (§2.3/§2.4 below).
- Dose precedent (MEASURED): DE PER-at-floor @100 steps, contrast @500;
  PT floor @250; Kabyle emphatics 3–4k; Arabic q 3k. New-axis (out-of-hull)
  traits cost 500–3000 steps; in-hull access costs ~100. Estimates below use
  100/250/500/1000-step screens, never hours.

## Ranked summary

| rank | candidate (trait-first) | what's new | measurer today | floor | verdict |
|---|---|---|---|---|---|
| 1 PRIMARY | Georgian ejective stops pʼ tʼ kʼ (+ affricates) | glottalic modifier on stops (hull: 2 affricate hosts, 73 tok); 3-way laryngeal × place | NONE — CPU hidden-probe build required | UNKNOWN — CPU first | CONDITIONAL PRIMARY: run only if CPU gates pass (PREREG §9) |
| 2 FALLBACK | Kabyle/Berber completion: spirants β ç ʝ + geminate emphatics | spirantisation series + quantity×ˤ (tˤː) on existing donor | spirants via recogniser/q-legs PARTIAL; geminate NONE | kab recogniser invalid for macro PER; contrast cells CPU | RUNNABLE FALLBACK: donor on workers, no download |
| 3 | Amharic ejectives (+ labialised kʷ) | same axis as #1, best data (51.5 h disjoint) | NONE | .483 INVALID | DEFERRED until recogniser fixed; do not train |
| 4 | Tamil / Malayalam retroflex (+ ɻ, geminates) | retroflex place breadth (ɻ ta-only) | marking VALIDATED, joint UNTESTED; recogniser emits 0 | ta .479 INVALID | TRAINING OFF (reopen gate stated); probe-only |
| 5 | Igbo tone + labial-velar k͡p | tone beyond yo; double articulation | tone UNTESTED (M\|L .59); k͡p NONE | UNKNOWN | DEFERRED until yo tone instrument built (CPU) |
| 6 | Zulu ǂ + ɬ (+ click accompaniments) | palatal click, lateral fricative | NONE calibrated; recogniser click-blind | .341 fails .30 | NOT JUSTIFIED as language acquisition |
| 7 | Gujarati breathy stops bʱ dʱ ɟʱ ɡʱ | breathy phonation × place | NONE (VOT/spectral-tilt unbuilt) | UNKNOWN | DEFERRED: heaviest QC + instrument debt |
| 8 | Hausa ejective/implosive/tone | kʼ + ɓ ɗ + tone | NONE | .408 INVALID (ZS1) | DEFERRED: CC BY-SA + 2-speaker BibleTTS caps value |
| — | Finnish/Japanese quantity | geminate/vowel length | NONE usable | UNKNOWN | DEFERRED: hull already long-massed; no instrument |

## 1. PRIMARY — Georgian ejective stops (trait-first screen)

**What's new.** Ejective modifier `ʼ` on stops pʼ tʼ kʼ (hull: t͡s/t͡ʃ only,
73 tokens) + affricates tʃʼ tsʼ + uvular qʼ (2,253 tokens in the measured
ka_ge census, §6 worker verification); three-way laryngeal contrast
(voiced / voiceless aspirated / ejective) × place — a composition surface

> CORRECTION (2026-12-25 night, Neon High review): the plain Georgian
> voiceless series is ASPIRATED [pʰ tʰ kʰ], not unaspirated. Any binary
> ejective-vs-plain probe can shortcut on absence of aspiration; hull
> unaspirated [p t k] hard negatives are mandatory (see NEON_RECONCILIATION.md).
the hull cannot fake by template (nearest trained neighbour is the plain stop
or the affricate ejective, PLAN §13.8 predictions: ejection lost or affrication
substituted). Phonotactics add heavy clusters (initial CCC, medial clusters
absent from hull languages) — a G-ctx stress the screen reads separately.
Labialised secondary (kʷ-type) is DOCUMENTED for ka inventories but label
presence in any receipted subset is UNKNOWN — counted only if the receipted
build shows tokens; not assumed.

**Dataset + licence (registry records).**
- FLEURS `ka_ge`: `google/fleurs` rev `70bb2e84b976b7e960aa89f1c648e09c59f894dd`,
  CC BY 4.0 (commercial-compatible with attribution). Per-config train
  ~2,100–3,400 examples, card ~10 h supervision; NO speaker_id (gender only) —
  speaker-disjointness via validation/test holdout, per-speaker cap via
  speaker embedding clustering is HYPOTHESIS, must be receipted. Status:
  candidate (not verified slice). NOT downloaded on either worker at last
  search (dgx FLEURS cache: cs/en/et/hi/it/ko/nl/pl/ru/tr only) —
  TODO-COORDINATOR to confirm current cache + pin download hash.
- CV22 `ka` (fsicoli mirror rev `ae911de2…`, CC0 card tag): CONDITIONAL —
  official HF repos withdrawn Oct 2025; Data Collective terms must be pinned
  at download. Use only as supplement after terms pinned; FLEURS is primary.
- IPA route: NONE receipted (no espeak-ng binary found dgx/dev 2026-12-17;
  no v3a ka rows). Screen requires an explicit receipted route (candidate MIT
  table or declared espeak route with row-level status) per AGENTS.md IPA
  provenance — silent fallback prohibited. TODO-COORDINATOR.

**Measurer status — the binding precondition.** Ejectives: NONE (no calibrated
cell in repo or STIT pin; recogniser `representable()` gate must pass first —
expected FAIL since hull ejectives are affricates only, recogniser vocabulary
behaviour on ka stops UNKNOWN). PER floor for ka: NO measurement exists.
Cheapest path (TRAIT §3, HYPOTHESIS recipe, MEASURED gates): (i) CPU floor on
FLEURS ka real audio (gate ≤.30); (ii) `representable()` check; if blind,
hidden-state pair probes tʼ\|t, kʼ\|k, pʼ\|p in Kabyle/Tamil mould validated
via `stit contrast.validate` (speaker-disjoint, AUC-lo ≥.75, permutation null)
+ codec tier; (iii) only then training. Burst/lag acoustic cues (creak +
glottalisation + following VOT) are corroboration, never sole judge — crude
80 ms spectral measures barely separate stops even on raw speech (PLAN §13.10).

**Expected transfer.** If ejective composes: held-out place (train pʼ tʼ,
generate kʼ) and unseen-language Amharic kʼ zero-shot are the transfer legs
(PREREG §6). Prior: modifier-on-trained-hosts transfer is PARTIAL for ˤ
(salience+consistency without guarantee); stop-internal features are the
mission's hard case (12.5 fps, 1–2 frames) — a negative here falsifies
"spreading-modifier success generalises to fast laryngeal features" for the
tested form, which is decision-relevant either way.

**Marginal cost.** Screen: one 1000-step run with saves @100/250/500/1000
(loop ~0.25 GPU-h realised; charged ~1.3 h train + 0.3 h/gen entries ≈2–3 h).
New-axis precedent (q needed 3000) warns 1000 may under-dose: stop rule
extends to 2000 only on monotone AUC rise (PREREG §3). Full promotion-grade
replication (2 seeds) ≈2× screen.

**Risks.** (1) Floor >0.30 → PER legs void, contrast legs still decidable via
probe (screen degrades to probe-only, labelled). (2) IPA route absent → DO NOT
RUN. (3) Cluster phonotactics may dominate PER and mask ejective learning —
mitigate with cluster-stratified panel + intervocalic subset as primary cell.
(4) EOS inheritance from D3 parent (PREREG co-primary).

## 2. FALLBACK — Kabyle/Berber completion slice (runnable without download)

**What's new.** Kabyle spirantisation series β ç ʝ (donor bases +5 over G1;
β intervocalic lenition, ç voiceless palatal fricative — DE acquired ç, but
Kabyle ç sits in a different phonotactic system with ʝ voiced twin) +
geminate emphatics tˤː (407 tokens, DONOR_ATLAS combinations) + labialised
uvulars qʷ (DOCUMENTED ar/kab). Tests quantity×secondary composition the
hull never shows (long hosts 23 pooled, but long×ˤ hosts = 0). Second Berber
donor (CV22 `zgh` Central Atlas Tamazight, CC0 CONDITIONAL) would test
"several donors of one feature" redundancy for ˤ — deferred until terms
pinned; Kabyle slice needs no new download (kab1b on both workers).

**Dataset + licence.** `kab1b_kabyle_cv17_pool`: CV17 kab, CC0 recorded
(coordinator summary; tarball-hash gap OPEN — upstream receipt still missing
per STATE, candidate not verified). 9,793 rows; DONOR_ATLAS Layer-2: 144 spk /
10.0 h. `boffire/kabyle-ljspeech` EXCLUDED (may contain synthetic; per-utterance
audit required, redundant with CV). Any fallback build must receipt the slice
hash + licence per row-set before training; historical K0 receipts do not
auto-authorise a new slice.

**Measurer.** Spirants: recogniser-based cells PARTIAL (ç\|x machinery exists
from DE, portability to kab voices NOT VERIFIED — CPU re-validation required);
β excluded from recogniser scoring by PLAN §13.9 (correct β heard as v/w) —
read via signal measures only, labelled exploratory. Geminate: NONE usable
(label-induced failure) — geminate leg is INCONCLUSIVE by construction until a
class-blind closure+burst duration instrument passes; the fallback's decidable
legs are spirant recall/FA + q/ˤ retention, geminate reported as measurement
development, not acquisition claim. tˤ\|t REJECTED, ħ identity NONE (ATLAS §2)
— cross-manner ˤ claims stay marking-only.

**Cost/risks.** Donor exists; screen ≈1.1 GPU-h realised / ≈4 h charged (one
run + spirant panels). Risks: tarball-hash gap (receipt must close or slice
stays diagnostic-only); β scoring blindness; geminate instrument debt.
Fallback fires if Georgian CPU gates fail (floor/IPA/probe) — it does not
need them.

## 3. Deferred candidates in detail

### 3.1 Amharic ejectives — best data, blocked evaluator
snapwre/amharic-speech CC BY 4.0 rev `4861d644…`: 51.547 h, 16,866 clips,
493 spk (train 360), speaker/prompt-disjoint, k-anonymity ≥5 (registry).
FLEURS `am_et` CC BY also exists. Novelty = ka axis + labialised kʷ
(label-absent in legacy Mixed23 labels, DONOR_ATLAS §3 — receipt must count).
Blocker: ZS1 floor .483 > .40 INVALID; recogniser cannot gate PER. Ejective
measurer NONE (same build as ka). Sequence: fix recogniser/floor (CPU) →
then am becomes the *transfer* language for a ka-trained ejective (PREREG §6),
not the training donor. Training am today buys INCONCLUSIVE by construction.

### 3.2 Tamil / Dravidian retroflex — measurer invalidity stated, not bypassed
Tamil recogniser floor .479 > .40 INVALID_EVALUATOR, 0 retroflex phones emitted
(night-2 receipt; PLAN §13.12-era gate). Reopen condition (Neon #5, binding):
full-utterance recogniser with real floor <.25 AND ≥.85 real retroflex recall;
only then a retroflex probe supplement. Marking probes on ta real speech are
VALIDATED (ɖ\|d .999, ɻ\|r .999, ʈ\|t medial .991, ɭ\|l .938; ɳ\|n REJECTED)
but joint identity UNTESTED and PER gating void — training Tamil now would
repeat the invalid-evaluator failure. Data (for the record): ta2/ta3 pools on
workers (licence/counts null in registry — TODO-COORDINATOR receipt);
IndicVoices CC BY gated-auto rev `c96f9088…` (ta train 422,963 ex., spontaneous
majority → heavy STIT QC) / IndicVoices_R rev `5f4495c9…` (ta 39,292 read);
FLEURS `ta_in` CC BY; CV22 `ta` CC0 conditional. Malayalam (ml: IndicVoices
339,508 / _R 31,106) shares the same floor/probe unknowns — floor UNKNOWN,
must be measured CPU-first; no advantage over ta until floored. Donor-atlas
ta slice: ʈ 3134 ɖ 4771 ɭ 4032 ɻ 1099 unique tokens, 5.8 h/39 spk — data
readiness is not the blocker; measurement is.

### 3.3 Igbo tone + labial-velar
FLEURS `ig_ng` CC BY; CV22 `ig` CC0 conditional. Novelty: lexical tone
H/L/downstep beyond yo labels + nasal vowels + k͡p/ɡ͡b (yo G1 mass NOT VERIFIED).
Measurer: tone UNTESTED (yo H\|L .78 PARTIAL, M\|L .59 unusable; STIT drops
tone by default); k͡p NONE. Correct sequence: build F0-contour tone instrument
on existing yo real speech (CPU, 0 GPU-h; H\|L and M\|L separate cells) →
then ig is a clean tonal test. Training ig today returns PER-only evidence.

### 3.4 Zulu clicks / lateral fricative
FLEURS `zu_za` CC BY (clicks lexical-frequency driven, not balanced — count at
receipt); v3a zu prefix exists. Hull already has ǀ ǃ ǁ via xh (thin: breathy/
click_nasal 102–109 tok); ǂ palatal click + ɬ are the only new segments.
Floor .341 fails .30 quotable gate; recogniser click-blind (registry rejected),
presence cue AUC .84–.89 dev-only, type .53–.70. A zu acquisition re-measures
xh's trait with a blinder instrument. Narrow ǂ-probe question later; no
language acquisition justified.

### 3.5 Gujarati breathy / aspirated retroflex
IndicVoices gu CC BY gated (216,331 ex. spontaneous; _R read subset only
1,129 train — use IndicVoices proper + STIT QC). Novelty: breathy-voiced stops
bʱ dʱ ɟʱ ɡʱ × place (hull breathy = 102 tok) + ʈʰ (hi 141 tok in Mixed23).
Measurer NONE: recogniser emits ʰ 0/45; VOT extractor design-only, never built.
Highest total cost (QC + VOT instrument + floor UNKNOWN). Hindi aspirated mass
already in hull as labels without acoustic proof (§5 ATLAS).

### 3.6 Hausa, quantity languages
Hausa: CLEAR BibleTTS CC BY-SA 4.0 rev `8b0c54c3…` (101.5 h but TWO speakers —
caps backbone value; ShareAlike quarantine) + CV22 `ha` CC0 conditional.
Floor .408 INVALID (ZS1). Ejective/implosive/tone measurers NONE. Deferred.
Finnish/Japanese quantity (FLEURS fi/ja CC BY; CV ja): hull long-mass already
41k pooled; geminate/length measurer NONE usable — acquisition today returns
PER-only evidence for a trait the recogniser barely represents. Revisit only
after a class-blind duration instrument passes (TRAIT §3 recipe).

## 4. Primary screen subset design (contrast-dense, not hours-based)

Georgian trait slice from FLEURS `ka_ge` train (eval readers = validation/test
held out; no speaker overlap asserted by utterance-id + embedding check):
- **Inclusion:** rows containing ≥1 ejective stop/affricate (pʼ tʼ kʼ tʃʼ tsʼ)
  in initial/medial positions; greedy coverage selection (`stit.select`,
  phonetic-coverage profile) maximising (place × position × following-vowel)
  cells with ≥5 tokens/cell target, speaker cap ≤8 rows/speaker (FLEURS has
  no speaker_id — cap by gender+embedding cluster, receipted as approximation).
- **Twin balance:** matched plain-stop rows (p t k + voiced b d ɡ) from same
  held-out split speakers, ratio ≈1:1 ejective:plain tokens.
- **Size:** ~400–600 rows (≈0.8–1.2 h at FLEURS durations) — sized by token
  cells, not hours; donor-share 0.25 draws give ~4 passes @500 steps.
  Unique-hours recorded in DATA_OUTCOMES form; selection receipt (builder +
  STIT hashes, two-build equality) required before training.
- **Held-out composition cell:** kʼ rows EXCLUDED from donor (train pʼ tʼ +
  affricates; test kʼ) in the transfer arm — see PREREG §6. Main acquisition
  screen trains all places; transfer arm is a second run only on PASS.
- **Panels:** eval100 (100 held-out rows, floor measured CPU-first);
  contrast panel ≥150 ejective + ≥150 plain-twin tokens, ≥40 speakers when
  identifiable, speakers eval-disjoint from donor (asserted in receipt);
  codec-tier twins (real audio through codec) beside real tier.

## 5. Fallback subset design

Kabyle slice from `kab_train.jsonl` (CV17): rows with β/ç/ʝ/geminate-emphatic
tokens, coverage-selected to ≥5 tokens/cell (spirant × position), plain-twin
balance (b/x/ʝ-twins + singleton emphatics), speaker cap (144 spk known),
eval-disjoint held-out readers. Geminate rows flagged `quantity_unmeasured`
in receipt — trained, but no geminate claim until instrument passes.
Same dose/replay contract as PREREG with donor swapped; spirant panels
replace ejective panels; q/ˤ retention legs retained.

## 6. Worker-side verifications — TODO-COORDINATOR (before any dispatch)

No training queues until each item is recorded with hash/date on the worker:

1. **Data presence/hash:** FLEURS `ka_ge` download pinned rev + archive sha256
   on BOTH workers (symmetric deployment); slice manifest sha256 + receipt
   (`stit.receipt.check` PASS, two-build equality); kab tarball-hash gap
   closed or fallback stays diagnostic-only.
2. **Speaker disjointness:** donor/eval speaker audit (FLEURS: validation/test
   holdout + embedding-cluster cap receipted; kab: client-id disjointness).
3. **IPA route:** frontend identity/version/table hashes per row + fallback/
   cleanup status (AGENTS.md contract); `NO_ROUTE` rows excluded, counted.
4. **Floor measurement:** ka real-speech PER floor on exact eval100 (CPU);
   gate ≤.30 PASS / >.30 probe-only / >.40 STOP. Re-confirm de/es/pt/ar floors
   unchanged on current recogniser pin (`2c73378`).
5. **Measurer calibration run:** ejective `representable()` + hidden-probe
   validation (speaker-disjoint AUC/BA + codec tier + negative controls FA
   ≤.05) on ka real speech; kab spirant portability re-validation. No receipt
   = no contrast claim (screen degrades to PER-level, labelled).
6. **Exposure-contract replay audit:** dry-run sampler draws (donor-share,
   replay languages incl. de/es/pt/ar rows actually drawn — SEQ46 regression
   test), TRIM manifest shas both sides, prompt-policy check (≥5 s prompt,
   no self-prompt leakage), `exposure_replay.py` EXPECTED draws recorded.
7. **Parent identity:** sha256 re-hash of chosen parent checkpoint + index
   match on target worker (MODEL_MATRIX shas); EMA tensor coverage check
   (`cpe.*` present — REVIEW_STATUS open item); disk ≥100 GB free; budget
   guard COMPLETE read; STIT pin `8b9631f3…` fingerprint both workers.
8. **Independent review:** preregistration + measurer recipe reviewed by
   second model (Neon High bundle <150KB inline, marker-confirmed) before
   queueing; HELD until GO. Listening preference never substitutes.

