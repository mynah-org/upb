# UPB — Universal backbone roadmap (2026-12-04)

Track: **worker A (DGX1), universal backbone research.** Basis: Sol §C / §E, Opus §1 / §C / §E,
`reviews/20261204/CROSS_REVIEW.md`, `DIRECTION_20261203.md` §5–8.

Path prefixes: `EA/` = worker A `regression/night/`; `EB/` = worker B `regression/night/`.

## Owner directives 2026-12-04 afternoon (binding)

- GO: Arabic donor corpus search and preparation on worker A, with STIT verification of licence, speaker diversity,
  audio quality, actual phonetic realisations and label accuracy BEFORE any training (agent report
  `overnight/arabic_donor.md`).
- Build the six-layer donor atlas (theory / labels+exposure / acoustically verified in real recordings / demonstrated
  by the backbone / encoder accessibility / cross-lingual reuse) → `DONOR_ATLAS.md`, builder in
  `regression/donor_atlas/` on worker B.
- Design a bounded causal pilot: conventional vs phonetic-coverage-optimised selection at matched language count,
  unique hours, exposure, initialisation and compute → `PILOT_COVERAGE_VS_CONVENTIONAL.md`.
- First focused redundancy test = U7 with THREE matched arms: Kabyle-only / Kabyle+Arabic / Kabyle with more speakers
  (speaker-diversity control at equal marked tokens and steps, so language diversity is not confused with speaker
  count or more data).
- Continue H1KV-x (U1) and the voice decomposition (U2); work through the remaining high-value Neon / DeepSeek / Fable
  ideas (U3 held-out feature, U5 shared-symbol + clean K2, E7 delta merge) without assuming the architecture or recipe is
  final (agent report `overnight/dgx1_u2_u3_u5.md`).
- Worker A progressively becomes the universal-backbone research track; worker B stays on stabilisation, cumulative
  acquisition and the integrated post-release candidate. **The tracks are independent: an INCONCLUSIVE deployment gate on
  worker B never blocks exploratory research on worker A.**
- Every result is reported in three separate conclusions: **scientific** (what we learned, with uncertainty),
  **engineering** (what works / is usable), **release-readiness** (frozen gates; unchanged thresholds).

## The objective, restated

The objective is **not** language count. It is one compact backbone holding a broad inventory of reusable acoustic and
phonetic capabilities, reached through a compositional phonetic encoder, with minimal language-specific adaptation:

donors chosen for phonetic variety → shared backbone = capability inventory → compositional encoder → new languages,
composition, reuse, light calibration.

## Where the evidence stands against that picture

| layer of the picture | status | evidence |
|---|---|---|
| Compositional encoder over **existing** capabilities | shown (strict holdouts, shuffled control) | `EA/Rx_summary.txt` |
| Adding a **missing** capability to the shared backbone | shown in-language, cheap | `EB/acquisition_costs.txt` |
| Interface reaching a new capability | shown after realignment on the same phones | `EA/KR4_kab_realign.txt` |
| Interface composing a **new feature** to unseen phones | **not tested** (Q5) | — |
| Capability **reusable** outside its donor (language, voice, context) | **not shown**: bound to the donor's voice in the adapted backbone; floor-controlled test INCONCLUSIVE | `EA/H1_reuse.txt`, `EA/H1KV.txt` |
| Donors chosen for **variety** produce a broader, more reusable inventory than donors chosen for count | **never tested** | — |

The working hypothesis behind the next experiments (INFERRED, both reviewers):
- a capability taught by one donor, through one speaker population, is learned *conditioned on that population's
  voice*;
- variety therefore needs **redundancy per feature**: ≥ 2 donor languages and many speakers for each capability;
- if it does not, the alternative is an explicit speaker-invariance mechanism in the objective.

## Results so far (update as they land)

| id | status | result (scientific / engineering / release) |
|---|---|---|
| U1 H1KV-x | DONE ≈11:05 UTC | **V1 supported**: DID(candidate − floor) +.313 [.182, .442], 96 pairs; replicated on new pairs only (+.397). Acquired capability is gated by the donor voice / engineering: single-donor capability not reusable with host voices / release: n.a. |
| atlas + pilot design | DONE | `DONOR_ATLAS.md`, `PILOT_COVERAGE_VS_CONVENTIONAL.md`; ar + kab + ta already give 10/12 validated contrasts in ≥ 2 languages |
| U6 Arabic corpus + probe generalisation | DONE | CV17 Arabic CC0, 657 train speakers; Kabyle probes valid on native Arabic for q, ħ, ʕ, ðˤ (sˤ INCONCLUSIVE) → H1 readings are not a Kabyle-voice probe artefact |
| U2 prompt decomposition | DONE ≈12:00 UTC | access does **not require the prompt's phonetic sequence** (SPK +.198 [.044, .350]; sequence content −.042 [−.152, .071]); identity vs spectral distribution vs local articulation vs donor-language statistics NOT separated / engineering: intervene on voice conditioning / release n.a. |
| U3 held-out emphatic (Q5) | DONE ≈12:00 UTC | **PARTIAL composition**: never-seen ðˤ reached via the pharyngealized column d .249 vs floor −.034 (ceiling .861); no-emphatic arm at floor / engineering: strengthen feature binding / release n.a. |
| K2C clean K2 re-run | queued (worker A) | — |
| V0 column toggle; VI-A activation interchange; VI-B training arms (VD, FZ, RS, CC) | queued (worker A), ETA 13:00 / 14:50 / 16:40 UTC | `overnight/voice_invariance.md` |
| U7 redundancy (sentinel then full) | being queued on worker B main lane | `overnight/u7_redundancy.md` |

## Experiment sequence for worker A (each pre-registered; generation-only first, training last)

Owner rule: when a result is inconclusive for sample size, add independent items before training.

| id | question | design (controls) | GPU | readings |
|---|---|---|---|---|
| **U1 = H1KV-x** | Is the voice gating specific to acquisition (V1), or a prompt / probe artefact (V2 / V3)? | The H1KV design over the full calibrated pool (≈ 98 pairs q|k + zˤ|z; Kabyle voice assigned per pair as in `h1_build.py`), systems candidate / table / floor / replay; same rule (`PREREG_H1KV_20261204.md`) | ~25 min | DID ≥ .15 with CI > 0 → V1; floor VE ≥ .15 and DID upper < .15 → V2 / V3 |
| **U2 = X2** | Does the voice gate come from speaker identity or from the prompt's phonetic content / accent? | 4 prompt kinds on the 2×2 items: Kabyle intact, Kabyle content-scrambled (keeps timbre), host intact, host scrambled; candidate + floor | ~30 min | scrambled Kabyle keeps the boost → speaker; boost lost → accent / phonetic priming; floor must not move |
| **U3 = Q5 / X6** | Does the interface compose a feature that was never active? | Realign the encoder on the K1 backbone **without sˤ** (or tˤ) rows; test access through the `pharyngealized` column alone. Controls: realignment with sˤ (ceiling), released encoder (floor), shuffled-feature realignment | ~45 min | held-out ≥ .5 × ceiling and shuffled ≈ floor → composition; ≈ floor → token memorisation |
| **U4 = X5** | Is retroflex reuse donor-based (Hindi in Mixed23)? | CPU first: validate the Tamil ʈ / ɖ probes on real Hindi speech. Then Tamil-taught ɻ requested in Hindi hosts with Hindi vs Tamil voices. Plus a CPU check: do the Tamil table rows learned table-only for ʈ / ɖ converge on the Hindi rows (cosine vs random rows)? | ~40 min | high cosine + Hindi-voice production → the interface found the existing donor capability: direct evidence for the thesis |
| **U5 = DeepSeek E2** | Does the same IPA symbol sound different per language (realisation prior)? | Shared symbols (t, d, r, l, a, i, u…) in 6 calibrated languages × tag × voice; acoustic cues vs real-speech per-language distributions; clean-prompt K2 re-run alongside | ~30 min | per-language realisation follows voice → the voice is the language selector; follows tag → FiLM works |
| **U6 = X1** | Do the Kabyle probes detect q / ħ / emphatics from non-Kabyle speakers? | Real native speech of another language with these phones (Arabic) vs the same speakers' plain k / h / z | CPU | hit ≥ .8, FA ≤ .15 → H1 readings become decisive; otherwise host-voice cells are UNSUPPORTED |
| **U7 = X4** (training, the decisive causal test) | Does cross-language redundancy make capabilities reusable? | 3 arms at equal steps and equal marked-token counts: (a) Kabyle only, (b) Kabyle + Arabic, (c) Kabyle with many more speakers. Read on the H1 panel in third languages + in-language + twins + preservation | 3 × ~30 min + eval ~1 h | (b) ≫ (a) ≈ (c) → variety with redundancy; (c) ≈ (b) ≫ (a) → speaker diversity suffices; all ≈ (a) → an explicit mechanism is needed (U8) |
| **U8 = X7** (only if U7 says data is not enough) | Can the objective enforce speaker-invariant acquisition? | KC-style margin on cross-speaker rows (true vs twin-swapped text under another speaker's prompt), or prompt dropout / a speaker-adversarial term | ~1 h | same readout as U7 |

U6 and U7 need Arabic speech with a phonemic transcription marking the emphatics. Selecting the corpus is an owner
decision: licence, download to worker A only, never to the Mac. Recommendation: one permissively licensed corpus with
≥ 10 h unique audio and ≥ 50 speakers, audited with STIT (below) before use.

## Phonetic coverage atlas (three layers, one segmenter)

Row = contrast × position × neighbour class × realisation. Columns:
1. **Theory**: in the donor's inventory, with dialect.
2. **Exposure**: labelled tokens, unique vs weighted hours, independent speakers, prompt diversity. Use
   `stit atlas` / `inventory` with `stit.ipa-seg/1`.
   - This resolves the ejective discrepancy: 84,404 labels in the STIT atlas vs none in `mixed23_exposure.json`.
   - It also resolves the q label defect: Korean "q" has uvular posterior .0024 against .68 for Kabyle.
3. **Demonstrated**: a calibrated generation test, with hit vs plain-twin false alarm and paired intervals, on
   held-out words and speakers. It survives onset / EOS / neighbour content.

A row changes from exposure to capability only at layer 3.

Feature classes and their instruments today:

| class | labels in Mixed23 | demonstrated | instrument | donor need |
|---|---|---|---|---|
| retroflex | 13.8k, Hindi only | Tamil ʈ / ɖ ≈ .9 table-only; ɻ / ɭ need the adapter | Tamil probes (ɳ invalid) | Hindi (more), Tamil; a third retroflex language for redundancy |
| uvular | 95.8k (q 96 % Korean labels) | ʁ (fr); q only after Kabyle acquisition | Kabyle probes | Arabic + Kabyle; audit the Korean labels |
| pharyngeal, emphatic | absent | Kabyle acquisition only, voice-bound | Kabyle probes | **Arabic, two dialects if possible (U7)** |
| aspiration, breathy | partial labels | not measured | none (VOT / H1–H2 to build) | Hindi, Mandarin, Korean with correct labels |
| tone | not labelled | none | none (F0-contour classifier to calibrate) | Mandarin / Vietnamese / Thai, Yoruba with tone-marked text |
| ejectives | discrepancy | not measured | none | Amharic + Georgian |
| implosives | 210k (sn, ha) | not measured | none | instrument first |
| clicks, ɬ | 176k / 43k (xh, zu) | **not measurable** (recogniser never emits them) | none | instrument or listening first; add no more click donors |
| vowel quality, quantity, stress | widespread / `long` 555k | PER-level only | none valid for length | instrument first |
| secondary articulation | velarised / palatalised (ru, pl) | not measured | none | Russian; Arabic / Kabyle for emphasis |

**Instrument rule.** A donor is acquired only for a feature class that has an instrument (calibrated probe, cue
measure or listening protocol). Otherwise its contribution cannot be scored.

## Donor recommendation (variety with redundancy; order follows testable coverage)

1. **Arabic**: second donor for ħ ʕ q and the emphatics (= U6 / U7).
2. **Hindi (more data) + Tamil**: the retroflex family; Hindi also brings aspiration / breathy voice (needs an
   instrument).
3. **A tone language with tone-marked text** (Mandarin or Vietnamese / Thai), once a tone instrument exists.
4. **Amharic / Georgian** ejectives, after resolving the labels.
5. **Clicks**: no new donor until clicks can be scored.

German, Czech, Italian, Turkish, French and Spanish stay as preservation and context sentinels. Shona stays in replay
as the implosive reference. Target size: 10–15 donors in total, added in tranches. Never all at once, because that
confounds attribution.

**Per-donor data requirements:**
- ≥ 5 h usable speech (8–12 h if available);
- ≥ 10 training speakers and ≥ 3 held-out speakers;
- verbatim transcripts and a controlled G2P;
- symmetric contrast examples per position;
- many short utterances from many speakers;
- independent prompts, i.e. no prompt-target overlap;
- dedup by source and content.

**STIT before any training on a donor:** `training-contract`, `scan`, `inventory`, `atlas`, `coverage-loss`,
`contrast-validate` per claimed contrast on held-out speakers, `calibrate-recognition` before any recogniser claim.

**Replay:**
- corrected rows only, stratified by language and speaker;
- once a second donor exists, rehearse the *other* donors of the same feature;
- replay-only is not a harmless control (cross-review §5.1).

**Stopping criteria for a feature class:**
1. in-language hit ≥ .8 with FA ≤ .15 on held-out speakers in every donor;
2. reuse d in ≥ 2 calibrated hosts ≥ .5 × in-language d, with the probe validated across voices;
3. held-out-member composition ≥ .5 × ceiling;
4. frozen preserve gate PASS, with no regression of earlier acquisitions or of measurable original-language contrasts.

Stop adding donors overall when the next candidate adds < 1 testable contrast per 10 h of clean data.

## Extend Mixed23 or rebuild from the English 24-layer backbone

- **Now: extend.** Acquisition is cheap (12–30 GPU-min) and preservation holds on content.
- **But:** stacking single-donor adapters gives a bundle of voice-bound skills, not a backbone (H1).
- **Intermediate step (recommended once U7 has read):** one **consolidation stage**:
  - a low-LR full continuation of Mixed23 on a curated, hours-balanced multi-donor mixture;
  - every target feature attested in ≥ 2 languages and ≥ 20 speakers;
  - clean prompts;
  - corrected Korean q labels;
  - then a head refit and one encoder realignment.
- **Rebuild** (Fable E7, the init × input 2×2; estimate 6–10 GPU-h for the pilot) only if the consolidated backbone
  still fails U7-style reuse. Run the small English-init pilot as an ancestry control in parallel only if worker A has
  idle time.

### Results update 2026-12-04 afternoon

| id | result | scope |
|---|---|---|
| V0 | The pharyngealized column is sufficient (.05 → .24) and necessary (.30 → .05) for the ðˤ probe response on the held-out encoder | probe response only; unpaired; specificity / acoustics open → P-DOSE |
| U2 re-read | The pooled content effect hides opposite signs: q is helped by scramble, zˤ is hurt | post hoc; 40 donor prompts → V-NAT |
| U7 sentinel | NO_GO (b lower bound −.012; 9 plain-k tokens) | permanent; A150 exploratory; U7S2 decides |
| K2C | s→ʃ reversion is not a prompt artefact; l→r inconclusive | recogniser only |
| F (Tamil EOS) | preserve PASS, ΔPER −.020; ɻ .84 / .01 vs .13 / .03 | full gate pending |

## 2026-12-04 night — unified donor-language and G2P roadmap (owner directive)

The G2P language-pack roadmap (`reviews/20261204_g2p_coverage*/`) and this donor roadmap are now **one** roadmap.
`DONOR_ATLAS.md` is the single atlas, extended per language and per contrast.

**Three sets**
- **S1 (current):** Mixed23's 23 languages plus Tamil, Kabyle and Arabic.
- **S2 (complementary additions):** missing or complementary capabilities. Candidates: Georgian, Sindhi, Igbo,
  Dholuo, Mandarin, Cantonese, Vietnamese, Thai, Japanese, Malayalam, Oromo, Somali, Beja, and Taa as a research
  reference only. S1 languages count wherever they add complementary capability.
- **S3 (compact pilot set):** about 10–20 complementary donors for the universal-backbone pilot. It may start from
  the original English 24-layer model rather than Mixed23.

**Atlas layers per language × contrast**
1. linguistic and articulatory inventory;
2. independent or permissive G2P pack and its maturity level;
3. UPB feature-v2 coverage and collisions;
4. permissively licensed speech, hours and licence verified per file;
5. observed acoustic coverage and speaker diversity;
6. existing backbone competence;
7. STIT evaluator readiness;
8. evidence of cross-language reuse and composition.

**Selection rule**
- Optimise for complementary acoustic diversity, not language count.
- Theoretical IPA coverage never stands in for learned acoustic competence: layers 5–8 decide, layer 1 only proposes.
- Packs are prepared progressively, reusing verified permissive resources and our independent implementations.

**Scheduling**
- Not a new infrastructure project.
- Order: finish the clean-room packs and the matched micro-training first. Both DGX tracks continue meanwhile.
- The S3 selection and the overnight / weekend training plan are produced in tonight's strategic reconciliation with
  Sol.
