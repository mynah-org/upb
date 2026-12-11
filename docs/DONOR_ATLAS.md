# UPB — Donor-language phonetic atlas (2026-12-04)

Purpose: choose donor languages for **acoustic / articulatory variety with redundancy** (each capability in ≥ 2
independent languages and many speakers), not for language count. This file is the readable view; the machine
record is on worker B, `regression/donor_atlas/` (CPU only, no audio read, no model run):

| file | what |
|---|---|
| `build_donor_atlas.py` | the builder (six layers, one segmenter, set-cover) |
| `donor_atlas.json` | the atlas: 97 contrast rows × 42 languages × 6 layers, language denominators, set-cover runs |
| `donor_atlas_tables.md` | the full generated tables (the appendix below is a copy of the main parts) |
| `run_stit.sh` + `atlas_mixed23_{unique,weighted}.json`, `inventory_phoible.json`, `segcheck_old_extractor*.json` | STIT runs (`atlas`, `inventory`, `segmenter-check`) |
| `power_reuse.py` / `power_reuse.json` | power of the reuse read-out from the H1KV-x pairs (used by `PILOT_COVERAGE_VS_CONVENTIONAL.md`) |
| `inputs_workerA/` | read-only copies of the H1 / H1KV / H1KV-x score files and items (worker A `regression/night`, `reuse_h1kv`, `reuse_h1`) |

Evidence labels: **DOCUMENTED** (inventory sources), **MEASURED** (counted or computed here, or copied from a cited
result file), **INFERRED**, **NOT MEASURED**, **NO INSTRUMENT**. Labels are not sounds: layer 2 is never read as a
capability. Path prefixes: `EA/` = worker A `regression/night/`, `EB/` = worker B `regression/night/`,
`DA/` = worker B `regression/donor_atlas/`.

## 1. How the atlas is built

- **Row** = contrast (marked | plain) × position in the word (initial / medial / final) × class of the following
  segment (vowel / consonant / word end). 97 contrasts in 12 feature classes plus a stress / tone row:
  vowel quality (incl. nasal vowels), quantity (vowel length, gemination), stress & tone, retroflex, uvular,
  pharyngeal / emphatic, laryngeal (aspiration, breathy, tense, voicing baseline), ejective, implosive, click,
  secondary articulation (palatalised, labialised, velarised, labial-velar), lateral fricatives, combinations
  (retroflex × aspiration, click × aspiration / nasal, labialised ejective, emphatic × length, …).
- **One segmenter**: `stit.segmentation.segment_word` = contract `stit.ipa-seg/1` (every modifier stays on its
  segment). Declared matching equivalences (recorded in the JSON): ascii g → ɡ, tie bars, dental / retraction /
  syllabicity marks ignored, breathy diaeresis ̤ = ʱ, length ignored except in quantity rows. The same function counts
  the Mixed23 manifest, the Kabyle and Tamil donor manifests, and keys the inventories.
- **Layer 1 (theory, DOCUMENTED)**: PHOIBLE-format inventories read in place from a CSV already on worker B (the
  allophant package data, licence of the underlying data CC BY-SA, nothing redistributed; sha256 in
  `inventory_phoible.json`). A contrast is DOCUMENTED for a language when at least one inventory of that language
  lists **both** members; the count of agreeing inventories is kept. Two declared corrections:
  - Kabyle: the only inventory omits the emphatics, ʕ and the spirants. Added from standard descriptions and the
    audited orthography rules (`regression/kab_acq/kab_orthography_rules.json`): DOCUMENTED-curated.
  - Hebrew: the Oriental-dialect inventory (keeps ħ / ʕ) is excluded. Public read-speech corpora record Modern
    Hebrew, which merges them; without the exclusion the set-cover picked Hebrew for ħ / ʕ.
  - Stress and tone typology: curated from standard descriptions (DOCUMENTED-curated, not machine-checked). PHOIBLE
    tone-segment counts are kept alongside.
- **Layer 2 (labels and exposure, MEASURED)**: Mixed23 training manifest (469,352 rows), counted both weighted
  (every row; repetition is exposure) and unique (each audio path once). Donor manifests on worker B: Kabyle
  `run/kab1b/kab_train.jsonl`, Tamil `run/ta3/train.jsonl` (Tamil rows only). A language **supports** a contrast
  when each member has ≥ 50 unique tokens and no known label defect.
- **Layers 3–6**: copied from the cited result files (calibration registries, acquisition / probe readouts, KR4,
  B5 / B5b, Rx, H1 / H1KV / H1KV-x). Nothing in these layers is recomputed here.

## 2. The ejective / segment-count discrepancy: resolved (MEASURED)

`stit segmenter-check` on the manifest labels, old extractor (`upb_iface.ipa.phone_string`, used by
`atlas_exposure.py` → `mixed23_exposure.json`) against `stit.ipa-seg/1` (`DA/segcheck_old_extractor_manifest.txt`):

- the old extractor maps **132 distinct labelled phones onto 49 segments**: **1,143,948 label tokens are counted as
  another phone**. It strips ʼ (84,404 ejective tokens become plain k / t / p / t͡s / t͡ʃ), ʰ (282,040), ʱ (90,240),
  ʲ (202,577), ʷ (143,711), nasalisation (135,613), and it turns **ç into c** (24,653 tokens: the palatal fricative
  becomes a palatal stop);
- it returns nothing for 5 labelled symbols (60,588 tokens);
- the stand-alone ː key in the old table (555,481 tokens) is length split from its vowel.

Verdict FAIL for any contrast-level use of `mixed23_exposure.json`. Its language rows and hours stay valid; its
phone and feature rows must not be used for donor decisions. The STIT atlas (201 keys) is the layer-2 reference.
Unique-audio counts from `stit atlas --unique` (`DA/atlas_mixed23_unique.json`, 285.86 h, 112,211 utterances,
matching the earlier scan):

| class | weighted tokens | unique tokens | languages (unique tokens) |
|---|---|---|---|
| ejective | 84,404 | 9,314 | am 7,007, ha 1,133, xh 929, zu 244 |
| click | 176,285 | 8,395 | xh 5,898, zu 2,497 |
| implosive | 210,477 | 6,241 | sn 5,397, ha 844 |
| retroflex | 13,838 | 3,560 | hi 3,552 |
| aspiration (incl. breathy marks) | 372,280 | 23,353 | xh 9,294, zu 7,846, hi 4,893, sn 1,320 |
| lateral fricative | 75,783 | 4,427 | xh 2,272, zu 2,155 |

The weighted / unique ratio is the repetition problem: Shona is 7.15 unique hours repeated 37×, Xhosa 9.33 h repeated
27×, Hausa 8.9 h repeated 10×, Hindi 4.97 h repeated 3.9× (`DA/donor_atlas.json` `languages`).

**Speakers are mostly unknown.** Speaker ids are recoverable only from MLS file names (de 116, es 86, fr 138, it 65
speakers in the unique rows). For CV-derived rows (cs et lg ru rw sw tr) the client-id map is not on the worker, and
FLEURS rows have no speaker id. Every "≥ N speakers" claim for an incumbent language is therefore NOT MEASURED. Donor
manifests do carry speakers: Kabyle 144 (10.0 h), Tamil 39 (5.8 h, Tamil rows of `run/ta3`).

## 3. New label defects found by the inventory audit (MEASURED, `DA/inventory_phoible.txt`; INFO / INVESTIGATE)

`stit inventory --phoible` compares each language's labels with its documented inventory.

- **Korean**: the labels contain **no aspirated and no tense stops** (kʰ pʰ tʰ, k͈/kˀ p͈ t͈ s͈ all absent) and
  contain q, ɫ, ɹ, f, v, ð, which are not Korean phonemes. Together with the q check (real Korean "q" onsets:
  uvular posterior .0024 vs .68 for Kabyle q), the Korean labels look like an English-trained G2P fallback. Korean is
  therefore **not** a laryngeal-category donor today, and its 7,450 unique "q" tokens are excluded from uvular
  support.
- **Hindi**: breathy-voiced stops are written with ʰ (bʰ dʰ ɡʰ), the aspiration mark. Breathy and aspirated are
  conflated in the labels, so "aspiration" exposure in Hindi includes breathy voice. No ʱ / ̤ occurs.
- **Amharic**: labialised consonants (kʷ, kʷʼ, …) and geminates are absent from the labels; the inventory lists them.
- **Hausa**: no vowel length, no palatalised or labialised series in the labels.
- **Russian**: English-like symbols (ɹ, ð, w, ɑː) occur in the labels. This is likely loanword G2P; NOT VERIFIED.
- **Yoruba**: carries H and L tone letters (44,596 unique), mid tone unmarked. It is the only Mixed23 language with
  tone in its labels.
- Small "q" counts in ha, rw, sn, yo are loanword labels.

## 4. Per-class atlas (condensed; full rows in the appendix and in `DA/donor_atlas_tables.md`)

Columns are the six layers. "L1" = languages documenting both members (Mixed23 count; candidate donors).
"L2" = Mixed23 languages with label support (unique marked tokens). Layers 3–6 cite the measured cells.

| class | key contrasts | L1 theory | L2 Mixed23 labels | L3 real-speech instrument | L4 shown by backbone (generated) | L5 encoder access | L6 cross-lingual reuse |
|---|---|---|---|---|---|---|---|
| vowel quality / nasal | y\|i ø\|e œ\|ɛ ɛ\|e ɔ\|o ɨ\|i ã\|a ɛ̃\|ɛ ɔ̃\|ɔ | widespread (ɛ\|e: 11 of 23) | front rounding fr de nl et tr; nasal fr pl yo hi; ɨ am ru pl pt | **PARTIAL**: recogniser realised-phone rates, 6 content-calibrated languages; no per-contrast vowel cell | PER-level only | NOT MEASURED | NOT MEASURED |
| quantity | aː\|a … ; tː\|t … geminates | 9–11 of 23 (vowels), 4–5 (geminates) | vowels nl hi cs lg et; geminates it et (tr hi few); Kabyle geminates 972–1,399 | **NO INSTRUMENT** (Beja / lg length cues label-induced) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| stress, tone | stress marks; tone letters | lexical stress en de nl it es pt ru (curated); tone yo ha zu xh sn lg rw (+ cmn yue vi th pa ig) | stress marks in 14 languages (espeak-style ˈ ˌ; none in am ha ko lg rw sn xh yo zu); tone only yo (H, L) | **NO INSTRUMENT** (stress rejected, it AUC .642; yo H/L .767 group-level only) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| retroflex | ʈ\|t ɖ\|d ɳ\|n ɭ\|l ɻ\|r ʂ\|ʃ ɽ\|ɾ | Mixed23: hi only (pl ru ʂ ʐ); candidates ta ml pa te bn ur sd (ɻ: ta only) | hi only (ʈ 1,758, ɖ 697, ɳ 559, ʂ 354 unique); ta donor ʈ 3,134 ɖ 4,771 ɭ 4,032 ɻ 1,099 | **VALIDATED (ta, L12 probes)**: ɻ\|r .999, ɖ\|d 1.0, ʈ\|t medial .991, ɭ\|l pooled .93 / final .986; ɳ REJECTED | ɻ .10 → .81 (adapter) vs .56 table-only; ʈ / ɖ .65 / .61 → .88 / .93, table-only .88 / .91 | ʈ / ɖ: released encoder = table (.92 / .95); ɻ: released .18, realigned .92; ɭ .71 on Mixed23 with no token | ʈ / ɖ: INFERRED reuse of the Hindi-labelled capability (no Hindi ablation); host-language reuse NOT MEASURED |
| uvular | q\|k ɢ\|ɡ χ\|x ʁ\|ɣ | q\|k: candidates ar kab ur wo sd; Mixed23 none | **none** (Korean q = label defect; fr ʁ has no ɣ twin) | **VALIDATED (kab)**: q\|k pooled 1.0 / medial 1.0 / final .996 | q .16 → .72 (Kabyle adapter) | released .23, realigned .78, table .71 | H1: host d .10 vs .72 in-language, **BOUND** |
| pharyngeal / emphatic | ħ\|h ħ\|χ ʕ\|ħ ʕ\|ʁ sˤ\|s tˤ\|t dˤ\|d ðˤ\|ð zˤ\|z | candidates ar, kab only (he excluded, see §1) | **none** | **VALIDATED (kab)**: ħ\|h .973, ħ\|χ 1.0, ʕ\|ħ .999, ʕ\|ʁ (initial / medial), zˤ\|z .976, sˤ\|s .928, ðˤ\|ð (medial / final); **tˤ\|t REJECTED** | ħ .37 → .98 (twin FA .57 → KC .062), zˤ .16 → .95, ðˤ .06 → .95, sˤ 0 → .55 | released encoder .00 on zˤ / ðˤ; realigned .96 / .96 (not composition) | zˤ\|z host d .21 PARTIAL; H1KV-x host-voice d .146 vs Kabyle-voice .417, DID +.313 [.18, .44]: **voice-gated (V1)** |
| laryngeal | pʰ\|p tʰ\|t kʰ\|k t͡ʃʰ bʱ\|b dʱ ɡʱ; tense p͈ t͈ k͈; voicing baselines | aspiration 4–6 of 23; breathy hi; tense ko | aspiration xh zu hi; breathy only xh zu (hi breathy written as ʰ); **ko: none** | **NO INSTRUMENT** (VOT, following-vowel F0, H1–H2 / CPP needed) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ejective | pʼ tʼ kʼ t͡sʼ t͡ʃʼ sʼ qʼ | am ha (+ zu xh); candidates ka (om) | am tʼ 3,205, kʼ 3,154, t͡ʃʼ 637; ha kʼ 1,133; xh t͡sʼ 375 (below min) | **NO INSTRUMENT** (ha ejective cue .64 not valid) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| implosive | ɓ\|b ɗ\|d ʄ\|ɟ ɠ\|ɡ | sn ha (ɗ\|d: one more); candidates sd ig | sn ɓ 2,293, ɗ 3,104; ha ɓ 181, ɗ 663 | **NO INSTRUMENT** (ha implosive cue .61 not valid) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| click | ǀ ǃ ǁ ǂ vs k; ǃ\|ǀ place | xh zu (inventory notation differs: STIT flags labels vs reference) | xh ǀ 1,337, ǃ 980, ǁ 836; zu ǀ 672, ǃ 626, ǂ 105 | **DEVELOPMENT** (old lab, not re-verified): click **presence** zu AUC .839, xh .892; type .53–.70 (not separable). The recogniser cannot emit clicks | NOT MEASURABLE (recogniser) / NOT MEASURED (detector) | NOT MEASURED | NOT MEASURED |
| secondary | tʲ sʲ rʲ pʲ (pal.), kʷ ɡʷ sʷ zʷ (lab.), ɫ\|l (velarised), k͡p ɡ͡b | palatalised ru pl (lt); labialised am ha (ar kab ig yue); k͡p yo (ig) | ru tʲ 11,450, rʲ 8,709, sʲ 7,263; ɫ ru tr ko; sn zʷ 3,523; yo k͡p 3,322; **labialised kʷ: no Mixed23 labels** | **DEVELOPMENT** (old lab): sn zʷ\|z centroid AUC .815 (before a / i) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| lateral fricative | ɬ\|l ɬ\|s ɮ\|l | zu xh | xh zu ~1,200–1,400 each | **NO INSTRUMENT** (recogniser recall .00–.06 on ɬ, rejected) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| combinations | ʈʰ\|ʈ ɖʱ\|ɖ kʷʼ\|kʼ qʷ\|q ǃʰ ᵑǃ t͡sʷ ʈ͡ʂ ʈ͡ʂʰ tˤː | ʈʰ: hi (+ ml pa te bn ur sd); ʈ͡ʂ: cmn; qʷ: ar kab | hi ʈʰ 141; xh ǃʰ 349, ᵑǃ 318; sn t͡sʷ 119; kab tˤː 407 | **NO INSTRUMENT** for any combination cell | NOT MEASURED | NOT MEASURED | NOT MEASURED |

Global layer 5 (MEASURED, `EA/Rx_summary.txt`): the feature encoder reaches phones withheld from its own training
**when the backbone already has them**: ɡ .856 vs shuffled .017, ʒ gap +.848, ɲ +.524.

## 5. Where labels ≠ verified ≠ demonstrated (the gaps that matter for donor choice)

1. **Labelled but not a capability.** Korean q: 7,450 unique labels, base model q in Kabyle words .12–.15, real Korean
   "q" not uvular. Hindi breathy labels carry the aspiration mark. Korean aspirated / tense labels are absent
   entirely.
2. **Labelled, an instrument exists only in a donor that is not in Mixed23.** Retroflex is labelled only in Hindi
   (3,552 unique tokens, 4.97 unique h). The validated retroflex instrument is Tamil-only, and Tamil retroflex
   stops are already produced by the frozen backbone (table-only .88–.91). That is the best correlational evidence
   of donor reuse, but no Hindi-ablation control exists (INFERRED).
3. **Demonstrated in-language, bound to the donor voice.** Pharyngeals, emphatics and q are acquired through one
   donor (Kabyle). In hosts they show at d .10–.21 with host voices, and the Kabyle voice raises them (H1KV-x,
   V1 supported). Single-donor acquisition gives a voice-gated capability: this is the redundancy argument for a
   second donor.
4. **Labelled, never verified, never demonstrated.** Ejectives (am, ha), implosives (sn, ha), lateral fricatives
   (xh, zu), aspiration / breathy (xh, zu, hi), labial-velars (yo), palatalisation (ru), front rounding, nasal
   vowels, length, tone (yo), stress. More donors for these classes cannot be scored today.
5. **Not labelled at all although documented in incumbents.** Labialised series (am, ha), Korean laryngeal
   categories, gemination in am / ha, mid tone in yo.

## 6. Instrument debt (what must exist before a donor for that class can be scored)

| class | instrument needed (on real speech first, then on generated speech) | real speech available on the workers to calibrate | priority |
|---|---|---|---|
| retroflex (redundancy) | the Tamil L12 probe recipe re-validated on **Hindi** real speech and on non-Tamil voices (U4) | hi (Mixed23 rows) | 1 |
| uvular / pharyngeal (cross-voice) | Kabyle probes validated on **Arabic** real speech and on non-Kabyle speakers (U6) | ar (worker B audio cache `ft-audio/ar_a1`, `ar_a2`) | 1 |
| ejective | burst + glottal-release / closure-voicing cue or an L12 probe kʼ\|k, tʼ\|t | am, ha (Mixed23 rows) | 2 |
| implosive | voicing-during-closure / amplitude-rise cue or an L12 probe ɓ\|b, ɗ\|d | sn, ha | 2 |
| aspiration / breathy | VOT + following-vowel F0 (aspiration); H1–H2 / CPP (breathy) | xh, zu (both labelled); hi needs relabelling | 2 |
| labial-velar, labialised | L12 probe k͡p\|k (yo); F2 / lip-rounding cue for Cʷ | yo; sn (zʷ cue exists) | 3 |
| tone | F0-contour classifier on syllable spans, calibrated per language | yo (H / L only) | 3 (needs tone-marked donors too) |
| quantity | duration on class-blind forced alignment, calibrated (unseen word, cross-speaker) | it, et, cs, de, nl, hi; kab geminates | 3 |
| clicks | click-type classifier (presence detector exists, development) | xh, zu | 4 (no new click donor) |
| lateral fricatives | probe ɬ\|l / frication-spectrum cue | xh, zu | 4 |

The L12 hidden-state probe recipe (`regression/kab_acq/kab_probe.py`, STIT `contrast-validate` registry format) is
the cheapest route for any discrete segmental contrast: a few hundred real tokens per member, held-out speakers,
unseen-word and permutation tests. It is invalid for duration and tone (no frame-level target).

## 7. Coverage-optimised donor set vs conventional (MEASURED from layers 1–3; set-cover in `build_donor_atlas.py`)

Rule (pre-declared in the builder):
- maximise the sum over contrasts of **testability weight × new independent-language support, capped at 2**;
- a candidate counts for a contrast only if its inventory documents **both** members;
- baseline support comes from Mixed23 label support (Korean q excluded);
- zu / xh and hi / ur count as one cluster each (not independent).

Testability weights (instrument constraint):
- 1.0: a validated real-speech cell exists for this exact contrast (12 contrasts);
- 0.5: a segmental contrast where the probe recipe is portable but uncalibrated (57; this is instrument debt);
- 0.25: a development cue only (2);
- 0: no instrument recipe (26: tone, stress, quantity, combinations, most clicks).

The pool is 19 candidate donors with an inventory source: ar kab ta ml pa te bn ur cmn yue vi th ka he ig wo sd lt om.

| selection (K = 6) | order | weighted score | validated-now contrasts with ≥ 2 independent languages | portable-probe contrasts with ≥ 2 | no-instrument contrasts with ≥ 2 | classes gaining redundancy |
|---|---|---|---|---|---|---|
| Mixed23 labels alone | — | — | 0 / 12 | 20 / 57 | 7 / 26 | — |
| **coverage-optimised** | **ar → kab → sd → ig → ta → ka** | **34.5** | **10 / 12** | **35 / 57** | 14 / 26 | pharyngeal / emphatic, uvular, retroflex, laryngeal, implosive, ejective, secondary, vowel quality |
| conventional (population rank) | cmn → ar → bn → ur → pa → te | 21.5 | 4 / 12 | 28 / 57 | 12 / 26 | pharyngeal / emphatic, uvular, retroflex, laryngeal, secondary, vowel quality |
| on-worker data only | ar → kab → ta | 26.0 | 10 / 12 | 25 / 57 | 13 / 26 | pharyngeal / emphatic, uvular, retroflex, secondary |

Marginal gains, coverage order:
- ar +10.5: q, ħ, ʕ, emphatics, kʷ / ɡʷ;
- kab +10.0: the second independent donor of the same set;
- sd +6.5: retroflex series, breathy stops, implosives ʄ / ɠ;
- ig +3.0: labial-velars, nasal vowel, breathy;
- ta +2.5: ɭ, ɻ, ɽ;
- ka +2.0: ejectives.

Conventional order:
- cmn adds +0.5 (ʂ); its tone and aspiration have no instrument;
- bn / ur / pa / te repeat retroflex and breathy;
- ur adds nothing independent of hi.

Reading:
- **The instrument constraint dominates.** Mandarin, Vietnamese and Thai carry the tone / phonation classes the
  roadmap wants, but today they buy almost no *testable* coverage. That cost is instrument debt, not a property of
  the languages.
- **The conventional choice reaches pharyngeals through Arabic too**, but leaves every validated contrast with a
  single donor except those Arabic covers. It never reaches implosives or ejectives, and it puts 3 of 6 slots on
  the retroflex / breathy family.
- **The on-worker set (ar, kab, ta) already reaches 10 of 12 validated contrasts with 2 independent languages.** It
  is the natural first tranche (= U6 / U7 + U4), and it needs no download.
- **Caveats.**
  - The validated-now tier is circular by construction: it favours the families we built probes for.
  - Sindhi and Igbo are chosen on inventories alone. Corpus size, speaker ids, script and G2P quality are
    NOT VERIFIED and need an owner decision before any download.
  - Arabic counts as one language over three inventories (MSA, Egyptian, Moroccan). Dialect choice matters for q
    (Egyptian ʔ) and must follow the corpus.
- **Stopping rule check (roadmap):** after ta, each further donor adds ≤ 2 testable contrast units. At 6–8 clean h
  per donor that is about 0.3 units per hour, above the "< 1 testable contrast per 10 h" stop. The set-cover
  therefore does not stop at K = 6. In practice the stop is instrument debt: the remaining classes have weight 0.

Recommended tranches (variety with redundancy, testable first):
1. **ar + kab + ta** (on the workers): U6 / U4 instrument validation, then U7. No download.
2. **Instrument tranche, CPU only** (§6, priority 2): ejective, implosive, aspiration / breathy probes on am, ha, sn,
   xh, zu real speech already on the workers. Plus relabelling: Hindi breathy, Korean laryngeal series, am
   labialisation.
3. **sd (or bn) + ka + ig**: owner decision on download, after step 2 makes their classes scorable.
4. **Tone donors** (cmn / vi / th, yo with full tone marking) only after an F0-contour instrument passes on yo real
   speech.

## 8. Open checks

- STIT `atlas` reports ᵑ / ᶢ as stand-alone phones (49,979 xh tokens, class "other"). `segment_word` attaches them
  to the click (`eᵑǀʱwele` → `ᵑǀʱ`), so the atlas path and the contract may differ on some rows. Check before
  counting nasal / voiced clicks. Becomes a STIT case if confirmed.
- The `iʼ` label (xh, a vowel with an ejective mark) is a label defect; it is counted as ejective in the STIT class
  table (iʼ is listed among ejectives).
- Layer 1 for candidate donors uses the union of inventories. Dialect-specific selection is applied only to Hebrew
  (and the Kabyle curation). Arabic needs the same once the corpus dialect is fixed.
- Arabic layer 2 is pending: there is no IPA manifest yet (another agent is preparing it). Metadata on worker B:
  CV17 ar train 28,362 clips / 32.3 h / **23 speakers**; FLEURS ar_eg 1,693 clips / 4.6 h, speaker ids unreliable.

---

## Appendix A — full contrast table (generated, `DA/donor_atlas_tables.md`)

### A. Languages (layer 2 denominators, stit.ipa-seg/1)

| lang | unique h | weighted h | repeat × | speakers identified (source) | stress marks (uniq) | tone letters (uniq) |
|---|---|---|---|---|---|---|
| am | 6.96 | 46.03 | 6.61 | 0 (unknown 2057) | 0 | 0 |
| ar | metadata only | – | – | {"clips": 28362, "hours": 32.34, "speakers": 23, "dropped": {"text": … | – | – |
| cs | 11.14 | 19.39 | 1.74 | 0 (unknown 5971) | 65814 | 0 |
| de | 20.0 | 32.68 | 1.63 | 116 (mls_filename 4856) | 109640 | 0 |
| en | 5.35 | 14.03 | 2.62 | 0 (unknown 1939) | 27890 | 0 |
| es | 17.54 | 30.36 | 1.73 | 86 (mls_filename 4211) | 110162 | 0 |
| et | 10.89 | 32.01 | 2.94 | 0 (unknown 4897) | 81030 | 0 |
| fr | 20.0 | 25.83 | 1.29 | 138 (mls_filename 4832) | 97738 | 0 |
| ha | 8.89 | 88.26 | 9.92 | 0 (unknown 2368) | 0 | 0 |
| hi | 4.97 | 19.37 | 3.9 | 0 (unknown 1641) | 37464 | 0 |
| it | 21.08 | 51.66 | 2.45 | 65 (unknown 2382, mls_filename 3451) | 113105 | 0 |
| kab | 10.0 | 10.0 | 1.0 | 144 (speaker_field 9793) | 0 | 0 |
| ko | 5.63 | 21.96 | 3.9 | 0 (unknown 1679) | 0 | 0 |
| lg | 20.0 | 66.21 | 3.31 | 0 (unknown 11587) | 0 | 0 |
| nl | 13.32 | 21.34 | 1.6 | 0 (unknown 4073) | 77256 | 0 |
| pl | 9.07 | 17.69 | 1.95 | 0 (unknown 2743) | 52392 | 0 |
| pt | 3.88 | 11.35 | 2.92 | 0 (unknown 933) | 29822 | 0 |
| ru | 15.0 | 33.71 | 2.25 | 0 (unknown 8158) | 80128 | 0 |
| rw | 19.88 | 65.85 | 3.31 | 0 (unknown 13495) | 0 | 0 |
| sn | 7.15 | 267.64 | 37.44 | 0 (unknown 1880) | 0 | 0 |
| sw | 28.18 | 93.24 | 3.31 | 0 (unknown 14954) | 169692 | 0 |
| ta | 5.77 | 5.77 | 1.0 | 39 (speaker_field 3447) | 35516 | 0 |
| tr | 11.91 | 30.26 | 2.54 | 0 (unknown 7844) | 51664 | 0 |
| xh | 9.33 | 252.69 | 27.1 | 0 (unknown 2598) | 0 | 0 |
| yo | 7.51 | 62.18 | 8.28 | 0 (unknown 1886) | 0 | 44596 |
| zu | 8.18 | 54.04 | 6.61 | 0 (unknown 1776) | 0 | 0 |

### A. Per-class contrast table

L1 = languages whose PHOIBLE-format inventory lists BOTH members (Mixed23 / candidates). L2 = Mixed23 languages with ≥ 50 unique tokens of each member (label support), with unique marked tokens; donor manifests (kab, ta) shown separately. T = testability weight used by the set-cover.


### vowel_quality

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| y|i | 0.5 | 6 | cmn yue | fr 16359, de 5127, nl 4033, et 2892, tr 2758 (below min: it 1) | – | NO CELL (PARTIAL) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ø|e | 0.5 | 7 | wo | fr 3629, tr 3458, de 3299, et 802, nl 611 | – | NO CELL (PARTIAL) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| œ|ɛ | 0.5 | 4 | yue | fr 2843, tr 2680, nl 2202, de 1131 (below min: it 1) | – | NO CELL (PARTIAL) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɛ|e | 0.5 | 11 | pa te bn ur vi th ig wo sd lt | fr 30852, de 27774, nl 24475, it 16906, tr 14914, yo 5129, et 4866, en 4729, ru 4512, ko 3440, es 3333, hi 2223, pt 1748, am 65 (below min: pl 29164, sw 1) | – | NO CELL (PARTIAL) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɔ|o | 0.5 | 10 | pa te bn ur vi th ig wo sd lt | nl 13349, de 11544, it 11331, fr 8427, yo 6015, tr 5045, en 2592, hi 1572, pt 1208, et 207 (below min: pl 25777, am 16, ko 12, ru 9) | – | NO CELL (PARTIAL) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɨ|i | 0.5 | 3 | ta ml th | am 28428, ru 16749, pl 13210, pt 7508 | – | NO CELL (PARTIAL) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ã|a | 0.5 | 3 | pa bn ig | hi 480 (below min: yo 1520) | – | NO CELL (PARTIAL) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɛ̃|ɛ | 0.5 | 4 | pa ur ig | fr 6182, hi 908, pl 363, yo 104 (below min: nl 5) | – | NO CELL (PARTIAL) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɔ̃|ɔ | 0.5 | 4 | pa bn ur ig sd | fr 10819, pl 2242, yo 1678 (below min: hi 3, de 1) | – | NO CELL (PARTIAL) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### quantity

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| aː|a | 0.0 | 10 | ar ta ml te vi th wo lt om | nl 13984, hi 13392, cs 8202, lg 5710, et 3528, tr 839, fr 378, it 162 | ta 8268/6111 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| iː|i | 0.0 | 10 | ar ta ml te ur th wo lt om | cs 15186, et 4775, en 2509, lg 2041, hi 1279, it 321, ko 129, ru 82, am 59, fr 54 (below min: de 19736, nl 49, pt 4) | kab 1/19489, ta 995/15992 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| uː|u | 0.0 | 10 | ar ta ml te ur th wo lt om | cs 2539, et 2018, lg 1923, tr 204, it 100 (below min: de 7262, en 2012, hi 1135, fr 44) | ta 707/2333 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| eː|e | 0.0 | 9 | ar ta ml te ur th wo lt om | nl 8943, cs 4922, et 3848, lg 3639 (below min: de 11975, hi 10066, it 30) | ta 1927/2826 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| oː|o | 0.0 | 11 | ar ta ml te ur th wo lt om | et 3282, lg 1813, en 661, tr 434, fr 352, cs 128, it 112 (below min: nl 8280, de 7892, hi 3549) | ta 1344/1233 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| tː|t | 0.0 | 4 | ar kab te bn om | it 6065, et 3591, tr 520, hi 143 (below min: pt 3) | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| kː|k | 0.0 | 4 | ar kab pa te bn om | it 2529, et 2296, tr 126, hi 86 | kab 1146/478 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| sː|s | 0.0 | 4 | ar kab om | – | kab 1158/7432 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| lː|l | 0.0 | 5 | ar kab te bn wo om | – | kab 1399/7627 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| nː|n | 0.0 | 4 | ar kab te bn wo om | – | kab 1183/13290 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| mː|m | 0.0 | 4 | ar kab pa te bn wo om | – (below min: it 1) | kab 972/8009 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### retroflex

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| ʈ|t | 1.0 | 1 | ta ml pa te bn ur sd | hi 1758 | ta 3134/7913 | ta: validated medial .991; pooled REJECTED | ta: base .65 -> adapter .88; table-only .88: as ɖ | ta: released .92 = table .92 | ta: indirect: Tamil stops reached by a new … |
| ɖ|d | 1.0 | 1 | ta ml pa te bn ur sd | hi 697 | ta 4771/6586 | ta: validated: pooled 1.0, medial 1.0 | ta: base .61 -> adapter .93; table-only .91: PRE… | ta: released encoder .95 = table .96 = real… | ta: indirect, as ʈ|t (table-only .91) |
| ɳ|n | 0.5 | 1 | ta ml pa te sd | hi 559 | ta 2055/9455 | ta: REJECTED (pooled .90, medial .889) -> NO VAL… | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɭ|l | 1.0 | 0 | ta ml pa te | – | ta 4032/6072 | ta: validated pooled .93, final .986; medial REJ… | ta: base .66, adapter .80, real .73-.77: near re… | ta: unmodified Mixed23 + released encoder .… | NOT MEASURED |
| ɻ|r | 1.0 | 0 | ta | – | ta 1099/12130 | ta: validated: pooled .999, medial .999; unseen-… | ta: base Mixed23 .10 -> adapter (B9 lora1500) .8… | ta: adapted backbone: table .88 / released … | NOT MEASURED |
| ʂ|ʃ | 0.5 | 2 | ta ml te ur cmn sd | hi 354 | ta 248/3245 | NO CELL (VALIDATED (ta)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ʐ|ʒ | 0.5 | 1 | – | – (below min: ru 6) | – | NO CELL (VALIDATED (ta)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɽ|ɾ | 0.5 | 2 | ta te bn sd | – | – | NO CELL (VALIDATED (ta)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### uvular

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| q|k | 1.0 | 1 | ar kab ur wo sd | – (below min: ko 7450 DEFECT, rw 36, ha 24, sn 20) | kab 2932/1624 | kab: validated: pooled 1.0, medial 1.0, final .99…; ko: LABEL DEFECT: recogniser uvular posterior on… | kab: base .16 -> K1 .72 (fa .00): ACQUIRED | kab: adapted: table .71 / released .23 / rea… | kab: H1: host d .10 [.03,.18] vs Kabyle d .7… |
| ɢ|ɡ | 0.5 | 0 | – | – | – | NO CELL (VALIDATED (kab q|k)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| χ|x | 0.5 | 0 | – | – (below min: hi 21) | kab 1538/0 | NO CELL (VALIDATED (kab q|k)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ʁ|ɣ | 0.5 | 0 | kab | – (below min: fr 48584, pt 958, it 2) | kab 5356/0 | NO CELL (VALIDATED (kab q|k)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### pharyngeal_emphatic

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| ħ|h | 1.0 | 0 | ar kab | – | kab 2857/703 | kab: validated: pooled .973, medial .982 (initial… | kab: base .37 -> K1 lora4000 .98 BUT twin h judge… | kab: adapted: table .99 / released .62 / rea… | kab: H1: INCONCLUSIVE (no usable host cell; … |
| ħ|χ | 1.0 | 0 | ar kab | – | kab 2857/1538 | kab: validated: pooled 1.0, initial 1.0, medial 1… | kab: base table .66 / fa .86 -> K1 .98 / fa .03 | NOT MEASURED | NOT MEASURED |
| ʕ|ʔ | 0.5 | 0 | ar | – | kab 2575/0 | NO CELL (VALIDATED (kab)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ʕ|ħ | 1.0 | 0 | ar kab | – | kab 2575/2857 | kab: validated: pooled .999, initial .998, medial… | kab: base .90 hit with fa .64-.74 (not discrimina… | NOT MEASURED | NOT MEASURED |
| ʕ|ʁ | 1.0 | 0 | ar kab | – | kab 2575/5356 | kab: validated initial .996 / medial .995; pooled… | kab: base table .39 -> K1 .95 (medial cell) | kab: adapted: table .95 / released .52 / rea… | NOT MEASURED |
| sˤ|s | 1.0 | 0 | ar kab | – | kab 346/8590 | kab: validated: pooled .928, medial .931 (57 mark… | kab: base .00 -> K1 .55: PARTIAL | NOT MEASURED | NOT MEASURED |
| tˤ|t | 0.5 | 0 | ar kab | – | kab 1137/1593 | kab: REJECTED (pooled; contexts not tested) -> NO… | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| dˤ|d | 0.5 | 0 | ar | – | – | NO CELL (VALIDATED (kab)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ðˤ|ð | 1.0 | 0 | ar kab | – | kab 3245/9759 | kab: validated medial .953 / final .952; pooled R… | kab: base .06 -> K1 .95: ACQUIRED | kab: adapted: table .96 / released .00 / rea… | kab: H1: INCONCLUSIVE (no usable host cell) |
| zˤ|z | 1.0 | 0 | ar kab | – | kab 924/1707 | kab: validated: pooled .976, initial .978, medial… | kab: base .16 -> K1 .95: ACQUIRED | kab: adapted: table .96 / released .00 / rea… | kab: H1: host d .21 [.08,.33] vs Kabyle .87 … |

### laryngeal

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| pʰ|p | 0.5 | 5 | ml pa te bn ur cmn yue th ka ig sd | xh 2096, zu 1623, hi 385 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| tʰ|t | 0.5 | 4 | ml pa te bn ur cmn yue vi th ka ig sd | zu 3225, xh 2914, hi 1071 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| kʰ|k | 0.5 | 6 | ml pa te bn ur cmn yue th ka ig sd | xh 2011, zu 1890, hi 743 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| t͡ʃʰ|t͡ʃ | 0.5 | 3 | pa bn ur yue ka ig sd | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| bʱ|b | 0.5 | 1 | te bn ur ig sd | xh 524, zu 412 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| dʱ|d | 0.5 | 1 | te bn ur ig sd | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɡʱ|ɡ | 0.5 | 1 | te bn ur ig sd | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| p͈|p | 0.5 | 1 | – | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| t͈|t | 0.5 | 1 | – | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| k͈|k | 0.5 | 1 | – | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| b|p | 0.5 | 18 | ar ta ml pa te bn ur th he ig wo sd lt | lg 37722, sw 15968, de 12937, tr 9650, xh 8994, nl 7345, fr 7292, es 7252, ru 6503, it 6497, cs 6294, rw 6203, ha 5969, zu 5215, am 4910, pl 4148, et 3645, en 2869, hi 2234, pt 1536, ko 1310, sn 598 (below min: yo 2936) | kab 278/0, ta 1901/7475 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| d|t | 0.5 | 19 | ar kab ta ml pa te bn ur th he ig wo sd lt om | de 31871, it 29292, fr 27739, nl 24383, et 18926, tr 15611, lg 12602, sw 12284, es 11295, ru 10491, ha 10411, cs 9817, pl 9312, ko 9051, pt 7044, rw 6599, en 6454, am 5316, xh 3235, yo 2970, hi 2304, zu 2225, sn 219 | kab 1391/1593, ta 6586/7913 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɡ|k | 0.5 | 19 | ar kab ta ml pa te bn ur he ig wo sd lt om | rw 26074, lg 19436, de 15345, sw 11948, et 8045, xh 6059, ru 5317, am 5115, it 4975, zu 4917, pl 4484, ha 4077, sn 3989, fr 3850, ko 3434, hi 2168, es 1867, pt 1457, yo 1379, en 1317, cs 1210, tr 894 (below min: nl 34) | kab 431/1624, ta 5998/8448 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### ejective

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| pʼ|p | 0.5 | 2 | ka | – (below min: am 11) | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| tʼ|t | 0.5 | 2 | ka om | am 3205 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| kʼ|k | 0.5 | 3 | ka om | am 3154, ha 1133 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| t͡sʼ|t͡s | 0.5 | 0 | ka | – (below min: xh 375, zu 16) | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| t͡ʃʼ|t͡ʃ | 0.5 | 2 | ka om | am 637 (below min: xh 554, zu 228) | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| sʼ|s | 0.5 | 1 | – | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| qʼ|q | 0.5 | 0 | – | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### implosive

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| ɓ|b | 0.5 | 2 | ig sd | sn 2293, ha 181 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɗ|d | 0.5 | 3 | sd | sn 3104, ha 663 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ʄ|ɟ | 0.5 | 0 | sd | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɠ|ɡ | 0.5 | 0 | sd | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### click

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| ǀ|k | 0.0 | 0 | – | xh 1337, zu 672 | – | NO CELL (DEVELOPMENT (zu, xh presence)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ǃ|k | 0.25 | 0 | – | xh 980, zu 626 | – | zu: DEVELOPMENT (old lab, 2026-11-27, not re-ver…; xh: DEVELOPMENT (old lab, not re-verified): clic… | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ǁ|k | 0.0 | 0 | – | xh 836 | – | NO CELL (DEVELOPMENT (zu, xh presence)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ǂ|k | 0.0 | 0 | – | zu 105 | – | NO CELL (DEVELOPMENT (zu, xh presence)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ǃ|ǀ | 0.0 | 0 | – | xh 980, zu 626 | – | NO CELL (DEVELOPMENT (zu, xh presence)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### secondary

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| tʲ|t | 0.5 | 3 | lt | ru 11450, nl 439, sn 75, pl 53 | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| sʲ|s | 0.5 | 2 | lt | ru 7263 (below min: pt 12, pl 9) | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| lʲ|l | 0.5 | 2 | lt | – (below min: pt 3) | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| rʲ|r | 0.5 | 1 | lt | ru 8709 | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| pʲ|p | 0.5 | 2 | ig lt | ru 1956, pl 548 | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| kʷ|k | 0.5 | 3 | ar kab yue ig | – | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɡʷ|ɡ | 0.5 | 3 | ar kab ig | – | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| sʷ|s | 0.5 | 1 | – | sn 185 | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| zʷ|z | 0.25 | 1 | – | sn 3523 | – | sn: DEVELOPMENT (old lab, not re-verified): cent… | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɫ|l | 0.5 | 0 | – | ru 12206, tr 11982, ko 4412 | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| k͡p|k | 0.5 | 1 | ig | yo 3322 | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɡ͡b|ɡ | 0.5 | 1 | ig | yo 2438 | – | NO CELL (DEVELOPMENT (sn zʷ|z)) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### lateral_fricative

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| ɬ|l | 0.5 | 2 | – | zu 1382, xh 1244 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɬ|s | 0.5 | 3 | – | zu 1382, xh 1244 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɮ|l | 0.5 | 1 | – | xh 1028, zu 773 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### combination

| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |
|---|---|---|---|---|---|---|---|---|---|
| ʈʰ|ʈ | 0.0 | 1 | ml pa te bn ur sd | hi 141 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ɖʱ|ɖ | 0.0 | 1 | te bn ur sd | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| kʷʼ|kʼ | 0.0 | 2 | – | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| qʷ|q | 0.0 | 0 | ar kab | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ǃʰ|ǃ | 0.0 | 0 | – | xh 349, zu 164 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ǃʱ|ǃ | 0.0 | 0 | – | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ᵑǃ|ǃ | 0.0 | 0 | – | xh 318, zu 112 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| t͡sʷ|t͡s | 0.0 | 0 | – | sn 119 | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ʈ͡ʂ|t͡s | 0.0 | 0 | cmn | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| ʈ͡ʂʰ|ʈ͡ʂ | 0.0 | 0 | cmn | – | – | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| tˤː|tˤ | 0.0 | 0 | ar kab | – | kab 407/730 | NO CELL (NONE) | NOT MEASURED | NOT MEASURED | NOT MEASURED |

### A. Position × neighbour detail for the contrasts with an instrument (unique tokens marked / plain)

- ʈ|t [hi]: initial 219/760, medial 1126/3515, final 413/934
- ʈ|t [ta]: initial 63/1788, medial 3047/6118, final 24/7
- ɖ|d [hi]: initial 182/1060, medial 318/898, final 197/346
- ɖ|d [ta]: initial 96/296, medial 4592/5972, final 83/318
- ɳ|n [hi]: initial 0/1200, medial 302/4439, final 257/1492
- ɳ|n [ta]: initial 0/1581, medial 2007/6413, final 48/1461
- ɭ|l [ta]: initial 0/104, medial 2941/3662, final 1091/2306
- ɻ|r [ta]: initial 0/509, medial 1057/10185, final 42/1436
- q|k [rw]: initial 6/10411, medial 30/16515, final 0/70
- q|k [sn]: initial 4/5255, medial 13/7881, final 3/49
- q|k [ha]: initial 3/5920, medial 17/6374, final 4/214
- q|k [ko]: initial 116/286, medial 6700/1510, final 634/5
- q|k [kab]: initial 301/38, medial 2232/1229, final 399/357
- ħ|h [kab]: initial 442/42, medial 1800/596, final 615/65
- ħ|χ [kab]: initial 442/218, medial 1800/1260, final 615/60
- ʕ|ħ [kab]: initial 397/442, medial 1981/1800, final 197/615
- ʕ|ʁ [kab]: initial 397/987, medial 1981/1772, final 197/2597
- sˤ|s [kab]: initial 68/2416, medial 239/4019, final 39/2155
- tˤ|t [kab]: initial 140/0, medial 883/129, final 114/1464
- ðˤ|ð [kab]: initial 57/4663, medial 1148/1965, final 2040/3131
- zˤ|z [kab]: initial 217/228, medial 665/1310, final 42/169
- ǃ|k [xh]: initial 22/4947, medial 950/11089, final 8/82
- ǃ|k [zu]: initial 16/2942, medial 606/7454, final 4/50
- zʷ|z [sn]: initial 2234/81, medial 1289/1456, final 0/7


Set-cover details (marginal contrasts per step, all variants including the pilot variants with Tamil and Kabyle reserved): `DA/donor_atlas_tables.md` and `DA/donor_atlas.json` → `setcover`.
