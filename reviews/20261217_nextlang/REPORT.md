# Next-language candidates beyond the current set — 2026-12-17 (CPU-only subagent report)

**Question.** Which language is the highest-information *next* acquisition for UPB's objective —
one shared backbone that acquires capabilities from few, phonetically representative languages,
retains them, composes never-trained combinations, and reuses them across languages/speakers
(`AGENTS.md` objective; selection by phonetic capacity — features, contrasts, combinations,
contexts, acoustic diversity — never by hours or language count; short continuations preferred)?

**Method and evidence classes.** Every number below is one of: **MEASURED** (read this session
from a committed artifact or a worker receipt via read-only `ssh` + `$STAGE/cpu.sh`), **DOCUMENTED**
(cited from a repo record, named per claim), **HYPOTHESIS** (my inference, labelled), or
**NOT VERIFIED** (listed in §7). Licence claims carry their evidence quality explicitly; nothing
was re-fetched from the network this session. No GPU job was queued, no queue was touched, no
worker file was written, nothing outside this directory was edited, and nothing was committed.

**Corrections to the task's premises (verified this session; they change the ranking logic):**

1. **The anchor set is 7 languages: cs/en/hi/it/sw/xh/yo. `rw` is NOT in it.** The G1/W2-HYBRID
   anchor was trained on 7 languages (`docs/MODEL_CAPABILITY.md` §1–2, MEASURED table there);
   the parent pool `r9pool7s` (11,412 rows) contains exactly cs/en/hi/it/sw/xh/yo, with xh at
   only 348 rows (DOCUMENTED, `reviews/20261216_night_acq/REPORT.md` §1.4). `rw` appears only as
   a zero-shot row: W2 PER 0.351 *below* its real-speech floor 0.484 on 10 utterances — a
   recogniser artefact risk, floor invalid (>0.30 and >0.40 gates; §3). Listing rw as an anchor
   capacity would overstate the hull.
2. **"DE needed 500 steps" is imprecise.** Worker receipts read this session (100-row panels,
   EMA): DE zero-shot 0.226 (floor 0.109, valid) → @100 **0.109/0.113** (at floor, both seeds) →
   @250 0.086/0.085 → @500 0.079/0.082. The PER-at-floor criterion is met at ~100 steps; what is
   measured only at 500 is the `ç|x` contrast cell (0.996/0.991 vs 0.314 zero-shot, QUOTABLE
   incl. codec, `reviews/20261217_contrasts/REPORT.md` §4/§6). So DE's step-to-criterion depends
   on which leg of the gate you price — PER ≈100, contrast evidence =500 (not measured earlier).
3. **PT-ANCHOR Stage-1 (§42) is falsified as a cheapening lever** (night-4 receipt, and the
   receipts below): the matched nasal parent (FR_R1) did **not** make PT cheaper than the
   non-nasal/non-Romance control (DE_R1). Details in §6. This directly answers "which initial
   capacities would have made DE/PT cheaper": the evidence supports *none by family proximity*.

---

## 1. Current state, verified

### 1.1 Anchor hull (G1 pool, symbolic coverage — MEASURED counts, capability not implied)

`reviews/20261215_research/PHONETIC_COVERAGE_G1_20261215.md`: 70 base segments, 70
(base,modifier) combos, 12 modifier names over 11,412 rows. Modifier host/token mass:

| modifier | hosts | tokens | reading |
|---|---:|---:|---|
| long ː | 23 | 41,058 | strong hull |
| aspirated ʰ | 18 | 3,752 | present (xh/hi mass) |
| nasalized ̃ | 7 vowels | 6,992 | present (yo/hi) |
| syllabic | 5 | 558 | thin |
| breathy ʱ | 4 (b + 3 clicks) | 102 | token-thin |
| click_nasal ᵑ (on clicks) | 3 | 109 | token-thin |
| voiced_diacritic (on clicks) | 3 | 22 | negligible mass |
| ejective ʼ | 2 (t͡s, t͡ʃ only) | **73** | stop ejectives effectively absent |
| dental / centralized / devoiced / raised | 1–2 | — | single-host (collinear) |
| **pharyngealized ˤ** | **0** | **0** | **entirely absent** |
| palatalized ʲ, labialized ʷ | not in the 12-name list | — | absent as hull modifiers |

The ≥3-hosts-per-modifier criterion fails for 6 of 13 modifiers (DOCUMENTED there). This hull —
not language names — is the correct baseline for scoring novelty in §3.

### 1.2 Acquisitions to date (all from parent W2-HYBRID EMA `0eedf70c…`, B3 recipe, 500 steps unless stated)

PER values below were re-read this session from worker `recognition.json` receipts (100-row
panels, cfg2, EMA); floors are the same panel's real-speech floors.

| language | zero-shot PER | FS0-analog (replay-only) | @100 | @250 | @500 | floor | contrast cell | status |
|---|---:|---:|---:|---:|---:|---:|---|---|
| fr (diagnostic arms, not cumulative) | 0.354 (ZS1) | 0.367 @1000 | acquired by 500 (0.104) | — | 0.104–0.105 | 0.178 (dose panel) | nasal cells QUOTABLE ×3 (D1) | testbed only; caps 10/13 @R3, 4/3 @R1 |
| de (§31) | 0.226 | 0.205 (DOCUMENTED, STATE night-1; not re-read) | 0.109/0.113 | 0.086/0.085 | 0.079/0.082 | 0.109 valid | **ç\|x QUOTABLE** 0.996/0.991 vs ZS 0.314 | acquired; promotion blocked (s23 retention CI-upper +0.0236 > +0.015, night-2) |
| es (§31) | 0.132 (ZS1, already ≤ floor) | not re-read | 0.088 | 0.091 | 0.087/0.093 | 0.109 valid | **INCONCLUSIVE** — ɾ\|r and lenition cells rejected on real speech (`20261217_contrasts` §3) | PER-level only; flat from 100 |
| pt (§39, standalone PTACQ) | 0.367 | 0.365 @500 (PTFS0 receipt) | 0.263/0.252 | **0.224/0.227** | 0.226/0.222 | 0.223 valid | **INCONCLUSIVE** — ɐ̃\|ɐ and ũ\|u cells REJECTED on real speech (`20261217_ptnasal`) | PER-level only; caps 12/11; not in cumulative chain |
| kab (historical donor) | q 0.121 (parent cell) | — | — | K0L/K0Lb 2k: joint zˤ 108/92 of 150, q-marked ≈0.49 | K0X 4k q 0.848/0.727 | recogniser floor invalid for macro gating (§24 stop) | sibilant joint QUOTABLE-adjacent (§2); tˤ\|t marking REJECTED; ħ identity untested | separate diagnostic checkpoints only; stopping regresses; **no checkpoint holds kab + anchor as a promoted cumulative parent** |
| ta (Tamil) | no W2 baseline | — | — | — | — | **0.479 > 0.40 → INVALID_EVALUATOR**, 0 retroflex phones emitted (night-2 receipt) | retroflex marking probes validated on ta real speech; **no valid recogniser** | **gated OFF — do not propose Tamil training** (reopen gate in §3 note) |

Sequential cumulative test (§34, the only one): W2→DE@500→ES@500 acquires ES normally
(0.093) but erodes DE by Δ**+0.0372** CI [+0.027,+0.048] (falsifier +0.03 fired). All three
preservation remedies screened at s11 fail their gates: capability replay Δ+0.0369, encoder
freeze Δ+0.0324, replay+EOS-anchor Δ+0.0360 (control +0.0372) — night-3 receipt §2, FINDINGS §34.
**There is therefore no verified cumulative parent beyond step 1 today.** Any "3rd cumulative"
candidate is a test of cumulativity, not a promotion-ready chain step.

### 1.3 PT-ANCHOR Stage-0/Stage-1 receipts (measured this session; §42 design)

Zero-shot PT PER by parent (100-row panel, floor 0.223):
W2 **0.367**, FR_R1@500 **0.378**, DE_R1@500 **0.400**, ES@500 **0.405**.
The §42 screen criterion (direct FR−DE ≤ −0.020, CI<0) was met (−0.0223 [−0.035,−0.009],
DOCUMENTED §42) although FR remained worse than W2.

Stage-1 PT acquisition @100 steps, by parent:

| parent → PT | @100 PER | @500 PER |
|---|---:|---:|
| W2 | 0.269 | 0.225 |
| DE_R1@500 | 0.264 | 0.231 |
| FR_R1@500 | 0.258 | 0.224 |

FR−DE @100 = **−0.006** (ns per night-4 receipt); supported iff ≥0.015 CI<0 **or** S\* cut ≥40% —
neither met ⇒ **anchor-transfer falsified at this dose** (night-4). All three parents reach the
floor by 500; the generic 100-step continuation effect (0.37→~0.26) dwarfs the parent effect.

---

## 2. Instrument inventory — what exists, what is populated, what is missing

### 2.1 Tools (verified present and hash-identical on both workers this session)

| tool | path (repo = worker `~/upb/…`, SHA-256 prefix verified equal dgx/dgx2/local) | status (DOCUMENTED `docs/RESEARCH_TOOLS.md` §§13–16) |
|---|---|---|
| `capability_atlas.py` | `6f06bc7b9faf4b36…` | Stable. Joins coverage + exposure (kind-tagged expected/realised/unknown) + recall/twin-FA with Wilson CIs + Manski bounds; fail-closed grades MEASURED / INCONCLUSIVE_SAMPLE / UNSUPPORTED_INSTRUMENT / NO_EVIDENCE. |
| `transfer_matrix.py` | `9b816f51c2626279…` | Experimental. Forward/backward trait rows vs a designated parent; split evidence/transfer grades; matched-trait Pareto, deliberately no scalar anchor score. |
| `exposure_replay.py` | `a2146d8d598e26d8…` | Stable. EXPECTED draws + bounds from sampler state; REALISED only from a validated counter dump (none exists for past runs). |
| `acquisition_cost.py` | `b1580bc817b3d1b2…` | Stable. First-candidate vs first-promotion-pass step from gate files; separates screening knee from promotion. |
| `phonetic_coverage.py` / `dataset_profile.py` / `identity_calib.py` / `challenge_generator.py` | in `experiments/prosody/` + `experiments/r9/next/` | The five reused layers the atlas joins (gap analysis `reviews/20261215_infra/`). |

Deployment (DOCUMENTED, STATE 2026-12-15 evening + gap analysis): tools built 2026-12-15,
deployed symmetric on both workers, hashes verified; real smokes only (artifact index 274 runs
on dgx2, EOS stress on BAL PV500, exposure replay on B1BAL donor 722 rows, challenge generator
on R3 with an honest 0-natural-minimal-pairs negative).

**Populated outputs: NOT FOUND (this session).** A read-only `find ~/upb-runtime -maxdepth 4
-iname '*atlas*'` on both workers returns only copies of `docs/DONOR_ATLAS.md` and STIT's own
`stit/atlas.py` — no per-checkpoint atlas JSONL exists yet on either worker. The historical
donor atlas (`docs/DONOR_ATLAS.md`, worker-B `regression/donor_atlas/`, 97 contrasts × 42
languages, set-cover ar→kab→sd→ig→ta→ka) is the layer-2 symbolic atlas for the old Mixed23
line, **not** a populated `capability_atlas.py` output for the W2 lineage. Practical consequence:
candidate scoring below joins the coverage receipts + recognition receipts by hand (as the
tools are designed to do once cells are exported); nobody should quote an atlas grade for
de/es/pt until cells are actually run through `capability_atlas.py` → `transfer_matrix.py`.

### 2.2 Measurer status per trait (DOCUMENTED: `reviews/20261216_measurers/TRAIT_MEASURER_INVENTORY.md`, re-verified against its headline this session)

Exactly one trait family approaches a calibrated *joint* (marking + identity, twin-controlled)
measurer today: **pharyngealisation on sibilant hosts** (marking AUC zˤ .976 / sˤ .928; identity
z-rest AUC .9952), and even there the legs are separately calibrated with no codec condition in
the original identity receipt (codec tiers have since closed for de ç and fr nasal, not for kab
cross-manner hosts). Everything a new candidate would need:

| trait needed by candidates | measurer today |
|---|---|
| ejective ʼ | **NONE** (no calibrated cell; recogniser `representable()` gate must pass first) |
| implosive ɓ ɗ | **NONE** |
| clicks (place × accompaniment) | **NONE** calibrated; presence cue AUC .84–.89 development-only, type .53–.70; recogniser cannot emit clicks |
| tone (H/M/L, contour) | **UNTESTED** — yo H\|L AUC .78 PARTIAL, M\|L .59 unusable; STIT drops tone by default |
| nasalisation | PARTIAL cell only; **pt cells REJECTED** this week (AUC .837/.838, CIs entirely <0.90) |
| quantity / gemination | **NONE usable** (label-induced cues fail on class-blind spans) |
| aspiration / breathy | **NONE** (recogniser emits ʰ on 0/45 hi, 0/46 zu real tokens) |
| retroflex stops/liquids | marking VALIDATED (ta); ɳ\|n REJECTED; joint identity UNTESTED — and ta recogniser floor invalid |
| pharyngealisation cross-manner (tˤ, rˤ), ħ/ʕ identity | tˤ\|t REJECTED, rˤ no probe, ħ\|h identity not_tested (n<20/half) |
| palatalisation/labialisation, labial-velar k͡p | **NONE** (one development cue zʷ\|z AUC .815, no held-out-speaker control) |

**Ranking consequence (binding logic):** a candidate whose headline trait has no measurer can
only ever return a PER-level INCONCLUSIVE at contrast level, however cheap the training is.
Information-per-GPU-hour must therefore discount instrument debt, not just training steps.
The cheapest instrument builds are CPU hidden-state probes in the Kabyle/Tamil mould
(real-speech calibration, speaker-disjoint, then codec tier) — GPU cost ≈0, but they are
preconditions, sequenced *before* any acquisition claim.

### 2.3 Evaluator floors available today (MEASURED receipts)

New-panel rule (§31): measure the real-speech floor on the candidate's own 100-row panel first
(CPU, 0 GPU-h); **floor >0.30 ⇒ panel UNCALIBRATED, fail closed** for promotion-grade PER;
>0.40 is the hard INVALID_EVALUATOR gate (Tamil 0.479). Verified floors: de 0.109, es 0.109,
pt 0.223 (all valid, re-read this session); fr 0.178 (dose panel). ZS1 panel floors (24-ish
utterances, DOCUMENTED via worker receipt read this session): am 0.483 ✗, ha 0.408 ✗,
ko 0.647 ✗, ru 0.436 ✗, tr 0.456 ✗, rw 0.404 ✗, yo 0.464 ✗, hi 0.537 ✗ at the 0.40 gate;
zu 0.341, xh 0.343, sn 0.310, et 0.359, nl 0.363, lg 0.370, pl 0.395 pass 0.40 but fail the
stricter 0.30 quotable threshold. **ka, ar, ig, vi, th, cmn, gu, fi, ja: no floor measurement
exists in any receipt found — NOT VERIFIED for every one of them.**

### 2.4 Data actually on the workers (MEASURED this session, read-only `ls`)

- `~/upb-runtime/exp/s1/`: `de_dose`, `es_dose`, `pt_dose`, `fr_dose` (+ frag/trim variants) on
  dgx; same plus `de3h_dose`, `fr72_dose`, `frnas_dose` on dgx2. **No ka/ar/ig/vi/gu/ja/fi dose
  directory exists on either worker.**
- FLEURS HF cache: dgx holds only cs/en/et/hi/it/ko/nl/pl/ru/tr configs (19 MB); dgx2 only
  `sw_ke`. **ka_ge, ar_eg, ig_ng, zu_za, vi_vn, am_et, gu_in, ja_jp, fi_fi are NOT downloaded.**
- PT donor receipt read this session: `pt_dose/R1.receipt.json` — "Common Voice Portuguese
  (recipe_eu pt subset via phoneme line v3a; deduplicated by path)", licence **CC0-1.0 RECORDED**,
  196 rows / 28 speakers / 0.81h custom build (build_dose eligibility yields 0 training readers;
  receipt states this). MLS de/es/fr receipts: CC BY 4.0 RECORDED (FR pattern, DOCUMENTED).
- IPA frontend: **no `espeak-ng` binary found on dgx or the dev machine** (checked this session);
  the phoneme-line `v3a` source that built de/es/fr/pt donors carries no ka/ar/ig/vi rows in the
  prefix inventory measured in `20261216_night_acq` §1.5 (zu/am/ha prefixes do exist there).
  Every non-MLS candidate therefore needs an explicit, receipted IPA route (candidate MIT table,
  declared espeak route, or phonetic transcription in the corpus) — invented or silent routes
  are prohibited by `AGENTS.md`. This is a build cost, not a GPU cost, and it is currently
  **unpriced for ka/ar/ig** (NOT VERIFIED).

---

## 3. Candidate table

Licence evidence quality: **(R)** = worker receipt read this session; **(V)** = verified
2026-12-15 from primary sources in `reviews/20261215_research/PUBLIC_DATASET_CANDIDATES_20261215.md`
(not re-fetched today); **(C)** = conditional/labelled gap there.

| candidate | novel features vs hull (§1.1) | novel combinations / structure | zero-shot PER (measured?) | data + licence (quality) | on workers? | floor / evaluator | measurer for headline trait |
|---|---|---|---|---|---|---|---|
| **PT as 3rd cumulative** (DE→ES→PT research arm; parent = SEQDEES ckpt, cf. §34) | nasal vowels shared with fr-donor/yo/hi; rhotic system shared es | nasal diphthongs (ɐ̃ʊ̃ system), reduced vowels ɨ/ɐ in unstressed position — distributional, like ES | ZS 0.367, FS0 0.365 (standalone W2 parent) | donor **exists**: 196 rows CC0-1.0 **(R)**; MLS pt CC-BY depth **(V)** if needed | ✅ donor + panels + PTACQ controls built | ✅ 0.223 valid, measured | ❌ nasal cells REJECTED → PER-only (like ES) |
| **Georgian ka** | **ejective stops/affricates pʼ tʼ kʼ tʃʼ tsʼ** — hull has ʼ on 2 affricate hosts, 73 tokens | 3-way laryngeal contrast (voiced / voiceless unaspirated / ejective) × place; heavy consonant clusters (temporal/phonotactic novelty) | not measured | FLEURS `ka_ge` CC-BY-4.0 **(V)** (~2–3k utts/config); CV22 `ka` CC0 via Data Collective **(C)** | ❌ not downloaded; no v3a ka rows | ❓ **unknown — CPU floor first** | ❌ NONE for ejectives |
| **Arabic ar** (2nd pharyngeal donor) | **pharyngealized ˤ (0 hosts in hull) + pharyngeals ħ ʕ + uvulars q χ ʁ mass** | emphatic × geminate (tˤː), labialised kʷ/ɡʷ (atlas L1), emphatic spread domain | not measured (kab parent q 0.121 is the only proxy) | FLEURS `ar_eg` CC-BY **(V)**; Halabi Arabic CC-BY **(V)** — phonetically transcribed but **1 speaker**; CV17 ar metadata 28,362 clips/32.3h/23 spk (DOCUMENTED atlas §8, unverified today) | ❌ not downloaded | ❓ unknown — CPU floor first | ⚠️ kab marking probes exist (sibilant VALIDATED); portability to ar voices NOT verified; tˤ probe REJECTED |
| **Igbo ig** (tonal slot) | lexical tone H/L/downstep (hull tone = yo H/M/L labels only, floor-invalid); nasal vowels; ATR vowel sets | tone × vowel-quality, tone × nasal-vowel; labial-velar k͡p/ɡ͡b — documented for yo in Mixed23 atlas, **mass in G1 yo rows NOT VERIFIED**, so novelty claim is provisional | not measured | FLEURS `ig_ng` CC-BY **(V)**; CV22 `ig` **(C)** | ❌ not downloaded | ❓ unknown — CPU floor first | ❌ tone UNTESTED (M\|L .59 on yo); labial-velar NONE |
| Amharic am (comparator for ka) | ejectives pʼ tʼ tʃʼ kʼ + labialised kʷ (label-absent in legacy) | ejective × place depth | ZS1: 0.591 gen vs **floor 0.483** | snapwre CC-BY 51.5h/493 spk speaker-disjoint **(V)** — best ejective data in the shortlist | ❌ not downloaded (legacy am rows exist in v3a prefixes, DOCUMENTED) | ❌ **0.483 > 0.40 INVALID** (ZS1 receipt) | ❌ NONE |
| Zulu zu (comparator) | clicks ǀ ǃ ǁ **already in hull via xh**; ǂ palatal click, ɬ lateral fricative | click × aspiration/breathy/nasal accompaniments (xh-thin mass: 102–109 tokens) | ZS1 floor 0.341 (fails 0.30 quotable gate) | FLEURS `zu_za` CC-BY **(V)**; v3a zu prefix exists (DOCUMENTED) | ❌ FLEURS not downloaded | ⚠️ 0.341 borderline; recogniser **click-blind** → PER cannot see headline trait | ❌ NONE calibrated |
| Vietnamese vi (comparator) | 6 tones as tone+phonation bundles (ngã/nặng), final-stop system | contour-tone × phonation (no hull precedent) | not measured | FLEURS `vi_vn` + CV22 `vi` **(V/C)** | ❌ | ❓ unknown | ❌ NONE (tone instrument debt identical to ig, phonation adds a second missing instrument) |
| Gujarati gu (comparator) | breathy-voiced stops bʱ dʱ ɟʱ ɡʱ (hull breathy = 102 tokens), retroflex × aspiration | breathy × place (4 hosts), murmured vowels | not measured | IndicVoices CC-BY-4.0 gated-auto **(V)** 216k examples, spontaneous majority → heavy QC; read subset only 1,129 train | ❌ | ❓ unknown | ❌ NONE |

Tamil note (not a candidate): reopen gate per Neon #5 (DOCUMENTED `reviews/20261217_neon5/`):
a full-utterance public recogniser achieving real floor PER <0.25 **and** ≥0.85 real recall on
retroflex phones; only then a retroflex probe supplement. Until then Tamil training is off the
table regardless of data readiness (5.77h donor exists, DOCUMENTED night_acq §1.3).

Also considered and deferred without a table row: Finnish/Japanese quantity — hull already
carries long-vowel mass (41,058) and Italian geminates; quantity has no usable measurer
(§2.2), so a fi/ja acquisition today could only return PER-level evidence for a trait the
recogniser barely represents. Revisit only after a class-blind duration instrument passes.

---

## 4. Ranking by information-per-GPU-hour (for the objective, not for language coverage)

Cost basis (MEASURED this session): a 500-step B3-recipe train loop elapsed **449–474 s**
(DEACQ/ESACQ/PTACQ/PTA arms) ⇒ **100 steps ≈ 90 s ≈ 0.025 GPU-h loop**; a 100-row generation
elapsed 171–190 s ≈ **0.05 GPU-h**. Charged precedent (guard `stage_estimate_h`, DOCUMENTED
night_acq §4.3) is flat and dominates accounting: 1.3 h per train entry / 0.3 h per gen entry
regardless of steps. A full §31-style language cycle (2 seeds + FS0 + baseline) ≈ **1.1 GPU-h
realised / ≈8.5 GPU-h charged**. The discriminating screen proposed below (floor CPU-first →
zero-shot gen100 → one 100-step donor arm + one 100-step FS0-analog, each gen+scored) costs
**≈0.13 GPU-h realised / ≈1.9 GPU-h charged** (2 gens + 2 trains; coordinator declares per
entry). Screen gates (fail-closed, §31 precedent): floor >0.30 stop; acquisition = donor@100
PER within 0.05 of floor **and** paired Δ vs zero-shot CI<0 **and** vs FS0-analog; contrast
cell where calibrated, else the claim stays PER-level and is labelled so.

| rank | candidate | why this rank (information ÷ cost) | screen cost driver |
|---|---|---|---|
| **1** | **PT as 3rd cumulative step** (SEQ DE→ES→PT, s11 screen first) | Highest *cumulative-objective* information per GPU-h: donor, panels, floors, FS0 and standalone controls all exist (0 build cost); the open scientific question is precisely whether a 3rd step compounds the measured step-2 erosion (Δ+0.037, remedies all failed) or saturates. A negative answer (further erosion) is as decision-relevant as a positive one and costs one screen. Caveat: PER-only evidence (nasal cell rejected) and PT standalone is cap-heavy (12/11) — caps/PV are co-primary readouts, not afterthoughts. | screen ≈0.13 realised / 1.9 charged GPU-h; full arm if screen passes ≈1.1 / 8.5 |
| **2** | **Georgian ka** (conditional) | Only candidate adding a whole missing modifier axis (glottalic ejective on stops, 3-way laryngeal × place = composition surface) with a clean CC-BY route. Rank is *conditional*: CPU floor measurement (0 GPU-h) must pass ≤0.30 and an IPA route must be receipted before any GPU-h is spent; ejective probe must be built on real speech (CPU) for contrast-level claims. If floor fails, ka drops below ar/ig automatically. | floor+IPA+probe = CPU first; then screen ≈0.13 / 1.9, full ≈1.1 / 8.5 |
| **3** | **Arabic ar** (FLEURS ar_eg primary; Halabi only as phonetic-annotation supplement, never as speaker-general donor) | Second independent donor for the hull's largest hole (ˤ: 0 hosts) — directly tests the objectives.md open question "several donors of one feature reduce binding to one donor's voices" (never tested), which kab alone cannot answer. Best measurer portability of the new-trait set (kab probes exist; re-validation on ar real speech is CPU). Discounted for single-speaker Halabi trap, unknown floor, and dialect/IPA route work. | as ka: CPU gates first, then screen ≈0.13 / 1.9 |
| **4** | **Igbo ig** | Real tonal novelty beyond yo (H/L/downstep vs yo's floor-invalid H/M/L) plus possible labial-velar/ATR combinations — but the tone instrument does not exist (yo M\|L AUC .59), so a training screen today cannot decide the headline claim; it would return PER-only evidence about segmental content. Correct sequencing: build the F0-contour tone instrument on *existing* yo real speech first (CPU, 0 GPU-h), then ig becomes a clean tonal test. Until then its information/GPU-h is capped by instrument debt. | instrument (CPU) → floor (CPU) → screen ≈0.13 / 1.9 |
| 5 | Amharic am | Best ejective *data* (51.5h, CC-BY, speaker-disjoint) but **evaluator-blocked**: floor 0.483 invalidates PER gating with the current recogniser. Spending GPU-h here before a recogniser fix buys an INCONCLUSIVE by construction (same failure mode as Tamil). CPU-only recogniser work is the next step, not training. | 0 GPU-h until evaluator fixed |
| 6 | Zulu zu | Clicks are largely redundant with xh in the hull (ǀ ǃ ǁ present; only ǂ/ɬ are new, thin); recogniser is click-blind and floor 0.341 fails the quotable gate. A zu acquisition would mostly re-measure xh's trait with a blinder instrument. A narrow ǂ-probe question could be posed later; a language acquisition cannot be justified. | not screened |
| 7 | Vietnamese vi | Genuine phonation×tone novelty, but two missing instruments (tone + phonation), unknown floor, unverified tone-marked IPA route. Strictly dominated by ig (same tone debt, one instrument) until the tone instrument exists. (Mandarin cmn: same debt; its AISHELL route is licence-ambiguous and was downgraded in the candidates report — FLEURS/CV only.) | not screened |
| 8 | Gujarati gu | Breathy novelty is real but data is spontaneous-majority gated material needing heavy QC, floor unknown, no breathy measurer. Highest total cost (data cleaning + instrument + floor) for a trait family partially probed by hi/xh-label mass already in hull. | not screened |

**Sequencing recommendation (HYPOTHESIS-class design, for the coordinator's preregistration —
nothing here is queued):** (i) approve the PT-cumulative s11 screen now (all inputs exist;
result decides whether cumulativity needs a consolidation mechanism before any further chain);
(ii) in parallel, CPU-only and 0 GPU-h: ka + ar floor measurements on FLEURS real audio and IPA
route receipts, ejective probe build on ka real speech, yo tone-instrument build — these four
CPU items decide ranks 2–4 before any GPU-h is committed; (iii) am/zu/vi/gu stay deferred
until their named blockers clear. This ordering spends the first GPU-h on the only question
whose inputs are complete, and spends CPU (free under the budget) on converting conditional
candidates into decidable ones.

---

## 5. What "anchor set" the evidence now supports

**MEASURED — capacities proved cheap to add later (PER-level, 100–500 steps from W2):**
- *Access-shaped, combinatorial-only content* (es): zero-shot already at floor (0.132 vs 0.146
  ZS1; 0.088 @100 on the dose panel, flat to 500). The backbone already had the gestures; what
  remains unmeasured is whether it *separates* the twins (ɾ|r, lenition) — cells rejected.
  Cheap to add *as a language*, unproven *as contrasts*.
- *A wholly new segment with a positional twin* (de ç): 0 hull tokens → 0.996 judged-positive
  by 500 steps with twin FA 0.057–0.071, retention-clean at R1/R2 doses (caps 1/0, 1/1).
  Segment novelty per se is **not** the expensive part when a valid floor + calibrated cell exist.
- *Nasality as a system* (pt): floor by 250 steps from three different parents alike (§1.3) —
  but caps 12/11 standalone, i.e. the EOS cost, not acquisition, is the binding constraint for
  nasal-final donor distributions (FRNAS partial-cause result, night-3: removing nasal-final
  rows cuts FR caps 10/13→7/7 at PER +0.012).

**MEASURED — what did NOT make later acquisitions cheaper:**
- *Family/nasal-matched parentage* (PT-ANCHOR §42): FR_R1 parent beat DE_R1 parent by only
  −0.006 PER @100 (ns) despite a real −0.022 zero-shot screen advantage; W2 itself was within
  0.011 of FR @100. The screen advantage (zero-shot PER) does **not** convert into acquisition
  speed. Any anchor-selection rule based on "closest relative first" is falsified at this dose
  for pt; the generic continuation effect dominates (HYPOTHESIS: parent identity matters only
  where the parent supplies a *feature axis* the donor lacks — pt/fr share nasality but pt's
  bottleneck was never nasality access).
- *Replay composition, LR decay, donor-dose halving, encoder freeze, EOS anchoring* as
  retention/caps rescues: each falsified for its tested form (FINDINGS Negative section).
  Dose effects are language-specific (FR R3→R1 caps 13→3–4; DE R1→R2 caps unchanged 1/1).

**The supported anchor-set statement (evidence classes explicit):**
1. (MEASURED) The 7-language W2 hull plus *diagnostic* (non-cumulative) acquisitions is the
   current reality; fr/de/es/pt were each added standalone in ≤500 steps at PER level, de at
   contrast level. No checkpoint today holds ≥2 acquired languages retention-clean — the
   cumulative chain is the open problem, and step-2 interference (Δ+0.037) is measured, not
   hypothetical.
2. (MEASURED hull counts + HYPOTHESIS design rule) The initial-capacity gaps that *would* have
   made later work cheaper are modifier-axis holes, not missing relatives: pharyngealized
   (0 hosts), stop-ejectives (73 tokens, affricates only), and ≥3-hosts-per-modifier failures
   (6/13 modifiers). A founding anchor chosen by the DONOR_ATLAS set-cover logic
   (ar→kab for ˤ/uvular redundancy, ka for ejectives, second tone donor after an F0 instrument)
   covers these axes with ≥2 independent donors each — that is the redundancy the current hull
   lacks, and it is exactly what ranks 2–4 above would supply.
3. (HYPOTHESIS, falsifiable by the §4 screens) Cheapness of future acquisitions will be
   decided less by anchor identity than by (a) a valid floor + calibrated cell existing before
   training starts (de vs es/pt contrast: only de yielded a quotable contrast claim), and
   (b) a consolidation mechanism defeating step-2 interference. Until (b) exists, adding more
   languages standalone from W2 buys diagnostic checkpoints, not a cumulative model — and the
   PT-cumulative screen (rank 1) is the cheapest measurement of whether that remains true at
   step 3.

---

## 6. NOT verified / gaps (explicit)

- Floors for ka, ar, ig, vi, th, cmn, gu, fi, ja: **no measurement exists** in any receipt
  found; all are CPU-measurable (real-audio recogniser pass) before any training decision.
- IPA/G2P routes for ka/ar/ig/vi/gu: **not verified** — no espeak-ng on dgx/dev (checked),
  no v3a rows for these languages in the measured prefix inventory, no candidate MIT tables
  checked this session. FLEURS supplies audio+orthography only.
- FLEURS per-config speaker counts/hours for ka_ge/ar_eg/ig_ng (API example counts only,
  DOCUMENTED in the candidates report); download + receipt must pin them.
- Whether G1's yo rows carry labial-velar k͡p/ɡ͡b mass (Mixed23 atlas says yo has them;
  G1-pool subset not counted this session) — ig novelty claim is provisional for this reason.
- DE ç judged-positive at 100/250 steps (cell applied at 500 only); ES FS0-analog value and
  DE FS0 0.205 taken from STATE/night receipts, not re-read from worker files this session.
- PTA-FR PV500 caps and the full §42 Stage-1 PV readouts (pt PER read; PV caps not extracted).
- Populated `capability_atlas.py`/`transfer_matrix.py` outputs: searched both workers
  (maxdepth-4 `*atlas*` find) — none found; deeper paths or other filenames NOT VERIFIED absent.
- Licence texts: not re-fetched this session; (V) items rest on the 2026-12-15 primary-source
  verification, (R) items on worker receipts read today. CV routes remain conditional (Data
  Collective terms not pinned). Voice/consent caveats from the candidates report apply to all.
- Budget guard not re-read this session (no GPU-h claimed or spent); coordinator re-reads
  before queueing any screen. No listening was performed; judged-positive rates are
  recogniser-posterior statements, not human judgements.
- Screening costs in §4 are extrapolated from measured 500-step/gen elapsed times (100-step
  arms not yet run in this exact form where noted as FS0-analog@100) — labelled estimates,
  charged-precedent accounting included precisely because realised loop time understates
  guard charges.

## Appendix — worker commands used (all read-only; Python via `$STAGE/cpu.sh` on dgx/dgx2)

```
ssh dgx  'date -u; ls ~/upb-runtime/exp/s1/; sha256sum ~/upb/experiments/prosody/{capability_atlas,transfer_matrix,exposure_replay,acquisition_cost}.py'
ssh dgx2 'ls ~/upb-runtime/exp/s1/ ~/upb-runtime/exp/nc1/ | grep -iE "PTA|PTACQ|PTFS|DEACQ|ESACQ|SEQ"'
ssh dgx2 cpu.sh: read PTACQ-S11/S23 E100/E250/E500 + PTFS0 recognition.json (floor/PER/caps)
ssh dgx  cpu.sh: read PTZS/PTXFER-{FR,DE,ES}/DEACQ/DEZS2/PTA-{W2,DE} recognition.json; train elapsed_s (DEACQ/PTA/SEQDEESR)
ssh dgx2 cpu.sh: read ESACQ E100/E250/E500, PTA-FR E100/E500 recognition.json; PTACQ/PTFS0 train elapsed_s
ssh dgx  cpu.sh: ZS1H recognition.json floors+valid_languages (23 langs); FLEURS cache config ls
ssh dgx2 'cat ~/upb-runtime/exp/s1/pt_dose/R1.receipt.json'  (CC0-1.0 RECORDED)
```
Local reads: `STATE.md`, `FINDINGS.md`, `docs/MODEL_CAPABILITY.md`, `docs/DONOR_ATLAS.md`,
`docs/SUPERVISED_TRACK.md` §§31–42, `reviews/20261215_infra/GAP_ANALYSIS_20261215.md`,
`reviews/20261215_research/{PUBLIC_DATASET_CANDIDATES,PHONETIC_COVERAGE_G1}_20261215.md`,
`reviews/20261216_measurers/TRAIT_MEASURER_INVENTORY.md`,
`reviews/20261216_night_acq/REPORT.md`, `reviews/20261217_{night2,night3,night4}/*`,
`reviews/20261217_contrasts/REPORT.md`, `reviews/20261217_ptnasal/REPORT.md`.
