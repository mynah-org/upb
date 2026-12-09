# Minimal modular G2P engine

Build a small, deterministic, CPU-only Python library that accepts text plus an explicit language/script/variety profile. Return structured pronunciations with source spans and unresolved fields. TTS, phonetic ASR and corpus relabelling consume the same result. Keep the engine and independently authored packs MIT. Package licensed external inputs as referenced files with their own notices. Use STIT for validation from the research tooling. The runtime can operate offline with local packs and selected lexica. [Owner direction](../../../PLAN.md#2026-12-04-evening--g2p--phonetic-frontend-direction-owner-binding)

## Extend the existing path

Keep the `Orth,Phon` reader and longest-match scan in [rule_g2p.py](../evidence/code/rule_g2p.py). Compile the CSV into simple unconditional rule records and add a small contextual overlay. Keep [RuleG2P](../evidence/code/ipa_words.py) as the compatibility wrapper for existing callers. Introduce a structured entry point and opt-in pack mode. Freeze parity fixtures for the legacy mode and baseline manifests. Use the existing Amharic and Swahili rewrite files as migration inputs. Move spelling-dependent fixes before phone emission, and express phone rewrites against explicit tokens.

1. **Text normalization and words.** Keep original text, word IDs and half-open Unicode code-point offsets. Normalize to NFC with an index map. Apply aliases and protected apostrophe sequences, then identify punctuation, word boundaries and script spans. For example, normalize Hausa `'y/’y/‘y/ʼy` to ƴ where licensed before stripping outer quotes. Preserve Ethiopic comma as a boundary. Assign child spans if one aligned word splits, with the original timestamp reference. A child without an observed timestamp has no independent time span. For scripts without reliable spaces, accept reviewed spans or a registered segmenter/reading hook. Limit the first Han and Thai pilot to supported spans and mark other boundaries unresolved.
2. **Exceptions, lexicon, context rules.** After script selection an optional morphology hook supplies conservative tags such as morpheme boundaries or noun-class prefixes. Look up scoped exceptions first, then the optional lexicon, then scan using contextual longest match. An ambiguous lookup can return attested variant candidates. Context can look left/right over normalized graphemes, named grapheme classes, a token edge or a supplied valid morphology tag. An unmet context allows the next eligible rule. A recognized underwritten grapheme can produce a known phone plus an unresolved feature.
3. **Typed phone output and prosody.** Emit an ordered list of canonical IPA segments plus stress and syllable-level tone metadata, with source spans aligned to grapheme matches. A rule emits a unit affricate explicitly, such as a single `t͡s`, or emits two segments such as `["t","s"]`. Represent simultaneous modifiers on the base, quantity and voicing separately, lexical/citation categories separately from verified surface prosody, and stress at its known nucleus. Use bounded ordered token rewrites to produce the pack's broad or surface reading. Every output cites the responsible rule, exception or lexicon entry.
4. **Consumer adapters.** Serialize strict IPA only for the chosen, sufficiently resolved scope. An ASR lexicon may use verified alternatives, each tied to its source. Use a strict UPB adapter for segment-to-feature projection with the exact v2 configuration and a checked serialization round trip. Keep original word IDs/timestamps in manifest consumers and account for every attempted span and utterance, including mixed script, digits, unknown segments, and dropped or empty rows. The legacy character filter, implicit diacritic fallback and global tie substitutions are examples of behavior to avoid in the opt-in pack mode. [Current word and cleaning path](../evidence/code/ipa_words.py) · [Current relabeller](../evidence/code/relabel_all.py)

## Pack format

Use UTF-8 JSON with a compact validated shape, existing CSV tables, and JSONL fixtures. A pack is immutable by version and names one profile and reading scope. The example uses an intentionally narrow Hausa segmental profile. Its rule fragment illustrates format and requires native sign-off before it could be used for labels.

```json
{
  "schema": "g2p.pack/0",
  "id": "ha-Latn-NG-boko",
  "version": "0.1.0",
  "language": {"iso": "ha", "script": "Latn", "variety": "Nigeria, Standard Boko"},
  "scope": {"reading": "segmental", "tone": "underwritten", "quantity": "underwritten"},
  "maturity": {"level": "experimental", "evidence": []},
  "extends": [{"id": "latn-common", "version": "0.1.0"}],
  "normalization": {"aliases_file": "aliases.json", "boundary_profile": "ha-apostrophe"},
  "classes": {"vowel": ["a", "e", "i", "o", "u"]},
  "base_map": "ha.csv",
  "rules": [
    {"id": "ha-initial-y-hook", "match": "ƴ", "left": {"edge": "word"},
     "right": {"class": "vowel"}, "emit": ["ʔʲ"], "priority": 0}
  ],
  "rewrites": "rewrites.json",
  "exceptions": "exceptions.json",
  "hooks": {"morphology": null, "lexicon": {"provider": "local-tsv", "asset": null}},
  "ambiguity": {
    "underwritten": ["lexical_tone", "vowel_quantity"],
    "unknown_grapheme": "mark",
    "multiple_readings": "return_attested_candidates"
  },
  "provenance": "sources.json",
  "fixtures": ["fixtures.jsonl"]
}
```

The loader validates schema versions, NFC-normalized rule IDs and literals, allowed IPA structure, context classes, source file references and all hashes. The provenance block in `sources.json` has one record per shipped rule/table/lexicon/fixture or external source consumed. Required fields are file path or named asset, covered rules or entries where relevant, source path or URL, upstream revision, SHA-256, licence identifier and licence file, copyright/attribution, origin and transformation, and review status with evidence. Internal authoring records cite the language-specific grammar or orthographic specification. Mixed-source assets retain component-level lineage or ship as separate files. An unreviewed external asset is unavailable to the release pack. `fixtures.jsonl` records ID, profile, input, expected phone tokens, boundaries or source span, expected unresolved fields and review/source reference. Generated Unicode and contrast variants inherit the hand-reviewed fixture's status and provenance.

### Inheritance and precedence

Packages depend on named, versioned data modules. Resolve dependencies once when loading a pack, reject cycles, and retain every origin in the resulting manifest. Use an opt-in common module for boundary/normalization utilities, then family fragments, then a leaf's explicit overrides. A family module exports reusable classes, rules, hooks' configuration and fixtures. It supplies neither a default variety nor transitive permission to redistribute inputs. Match input with the **longest eligible** key, then explicit numeric priority (larger wins). A leaf replaces a parent rule by ID using an explicit override or disable entry. Competing rules of the same length and priority that can both apply with different readings fail loading unless explicitly declared as an ambiguity producing named alternatives. An unconditional CSV mapping has low priority at its key length. To override a longer match, add a full-form exception or narrow the context of the longer rule. Runtime rule order stays stable across platforms.

Use one pass per stage. For the pilot, context predicates check one adjacent grapheme or a short fixed literal, a class, an edge or a morphology tag, with left and right combined by AND. Keep morphology hooks pure and registered in the engine, with a declarative choice of hook and version in the pack. Ship a local TSV lookup and a null morphology hook first. Full-form exceptions can cover known prefixes until a real morphology need emerges. A lexicon record keys a word by profile and optional morphological/context fields and holds one or more pronunciations, evidence, and scope. No network lookups or arbitrary pack code execution are required.

### Unresolved output is explicit

The result includes `status`, the known `segments`, and `issues[]`. Each issue has a source span, field, reason and optional evidence-backed candidates. A known segment with unspecified lexical tone can remain in the segmental output, carrying `tone: unknown` on its syllable. A profile where tone is absent has `tone: inapplicable`. A genuinely known mid tone carries its class and supported projection. A word with missing essential vowels, competing readings or a mixed/unsupported span returns alternatives or a partial result. Unknowns stay in structured metadata. TTS can consume a declared segmental scope when the only missing properties are outside that scope, and must reject or defer a span when the missing information is required. Training eligibility and counts use the same policy. ASR can keep approved alternatives and report unpronounceable spans. Neither adapter inserts a fabricated phone or sends the unresolved marker as IPA.

## Feature-v2 collision audit

The pack emits canonical IPA independently of UPB. Pin both UPB `SegmenterConfig(feature_version=2)` and the vectorizer's `version=2` in the adapter and manifest. The evidence's `upb_check.py` segments with the default v1 before parsing with both versions, so its counts alone cannot test a full v2 path. [UPB configuration and segmenter](../evidence/code/upb_phonetics.py#L175) · [Existing compatibility check](../evidence/code/upb_check.py)

Check three boundaries for every target and plain twin. Measure exact token arrays before and after the UPB segmenter, then exact vectors with matched boundary and stress flags, and finally tokenizer IDs or fallback when a pinned tokenizer is available. Preserve simultaneous IPA modifiers and reject baseless or malformed sequences such as standalone length, tie or click prefix. Map intentional aliases such as `g → ɡ` before collision testing. Fail the affected feature-dependent target on an unexplained merger, even when both IPA strings and tokenizer IDs are distinct. Store the pack/encoder/tokenizer versions, target pair, context, stage and disposition. Use STIT `inventory` for orthography/count rules and `segmenter-check` for segment preservation. Extend its existing collision coverage with a feature-vector fixture/case for the projection stage. Use that result and STIT `atlas` before declaring training exposure. [Prior audit](../evidence/PREVIOUS_G2P_REVIEW.md#feature-encoder-and-shared-text-handling) · [STIT integration records](../../../STIT_CAPABILITY_MATRIX.md)

| Synthetic pair, same boundary flags | Snapshot v2 result | Action |
|---|---|---|
| `t͡ʃ / c͡ʃ`, `t͡ʂ / ʈ͡ʂ` | Distinct tokens, equal vectors. Only frication place survives for a tied stop + fricative. | Mark closure-place-only contrasts unsupported in the feature path. Check mixed-place affricates in Sepedi and other donors. |
| `ʈ͡ʂ / t͡s`, `t͡ɬ / ɬ` | Distinct tokens and vectors on these probes. | Keep positive controls for different frication place and for affrication vs frication. Include mixed-place `p͡f` and `k͡x` before claiming the closure itself. |
| `k͡p / p͡k` | Distinct tokens, equal vectors. Tied stop place is an unordered set here. | A leaf may declare a canonical alias only when the two strings refer to the same intended unit. Keep genuinely distinct ordered events distinguishable in the structured output. |
| `a˥˩ / a˥˧˩` | Distinct tokens, equal vectors. Only tone endpoints are represented. | Preserve explicit lexical tone class and contour in the pack output. Keep unsupported contour differences out of a v2-only target claim. Check tone bearing on syllabic nasals and missing vs explicit mid. |
| `ᵑǃ / ǃ̃` | Distinct tokens, equal vectors. Both use the generic nasalization flag. | Keep click-place and accompaniment fixtures. Require explicit evidence before treating nasal accompaniment as equivalent to another mechanism. |
| `ɡʰ / ɡʱ`, `n / n̪`, `q / qʼ`, `k / kʷ` | Distinct tokens and vectors on these probes. | Keep aspiration/breathiness, dental place marking, ejectivity and secondary articulation controls. Check the actual corpus spelling and matched contexts separately. |

ATR class and whistling have no dedicated v2 feature. A retroflex implosive written `ᶑ` lacks a base. Korean fortis `͈` has no recognized modifier in the snapshot. The pilot can preserve these in pack metadata or canonical output for an appropriate consumer while assigning the UPB feature projection an explicit unsupported status. The phonology review must approve any narrower alias and identify the lost contrast. Keep v2 stable and record confirmed release blockers for a separately versioned feature extension. The table above is a synthetic audit of the supplied encoder and segmenter. A corpus-scale inventory and tokenizer/output-ID audit still requires the pinned assets.

## Pilot maturity

Record a target variety, pack version, eligible scope and evidence on every transition. Assign maturity only as far as the weakest in-scope required contrast.

| Level | Evidence to record |
|---|---|
| Experimental | Pinned draft and source ledger, declared scope and unresolved categories. |
| Structurally validated | Schema, fixtures, stable spans and denominators, NFC equivalence, supported IPA, v2 adapter checks where required and disposition for collisions. |
| Phonologically reviewed | A native reviewer or phonetic specialist has checked the scoped mappings and exceptions, written/default/missing tone policy and contested readings. Hold unrecoverable features or restrict to verified readings. |
| Acoustically validated | Independent real-speech annotations or a calibrated instrument for the target language and contrast, with held-out words, contexts, speakers and negative controls. Record the validated cells and sample sizes. |
| Training validated | A matched candidate and frozen baseline clear the declared contrast/twin, content, stopping/duration, preservation and serving gates with complete failure counts and run provenance. Record the STIT regression and independent review as required. |

Calibration work starts from STIT and previous Tamil, Kabyle, Beja quantity, Shona, Czech, voicing and Stage U evidence. Reuse an existing instrument within its validated scope. Where calibration is absent or insufficient, mark the relevant cell INCONCLUSIVE or UNSUPPORTED under the existing STIT contract. A compact blinded native comparison on held-out material can supply independent evidence. FLEURS WER, broad G2P agreement, labels, latent probes and teacher-forced loss each answer narrower questions. [Upstream validation plan](../evidence/G2P_COVERAGE_PLAN.md#validation-protocol-for-each-table) · [STIT capability matrix](../../../STIT_CAPABILITY_MATRIX.md)

## Build now in three to four engineer-days

| Time | Deliverable |
|---|---|
| Day 1, 6–8 h | Compile existing CSV into the core and add the versioned pack loader, normalization/spans and the backwards-compatible entry point. Smoke one repaired owner pack through the normal word/manifest interface. |
| Day 2, 6–8 h | Add bounded contexts, precedence, shared fragments, exceptions and the lexicon/morphology interfaces. Migrate one relevant rewrite and verify a tone-underwritten path. |
| Days 3–4, 8–16 h | Add strict IPA and UPB v2 adapters, per-file provenance validation and a STIT case/suite using the collision and boundary fixtures. Exercise an existing Nguni click pack and a marked-tone or regular seed pack as contract fixtures. Stop once phonetic ASR can consume known variants and UPB can consume an eligible manifest with exclusions accounted for. |

Language pack work then proceeds at the rates in [Batch 1](BATCH1.tsv). Later, add only demand-driven capabilities such as larger licensed reading lexica, syllabifiers and across-word rules, morphology or diacritization, additional scripts, native recordings, new calibration cells, and a versioned richer feature projection. A WFST or learned fallback becomes worthwhile when a measured error class and a usable data source justify it. The early pilots can use the cleared marked forms and keep all remaining spans explicit.
