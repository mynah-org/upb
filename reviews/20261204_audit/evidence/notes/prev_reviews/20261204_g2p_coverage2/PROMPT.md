# Follow-up: reduce the G2P effort and pick the first 16–20 donor languages

This follows your plan (`../evidence/G2P_COVERAGE_PLAN.md`, `../evidence/LANGUAGES.tsv`), your table review
(`../evidence/PREVIOUS_G2P_REVIEW.md`, `../evidence/G2P_FIXES.tsv`), the tables and code (`../evidence/tables`,
`../evidence/code`) and the donor atlas (`../evidence/DONOR_ATLAS.md`).

## The owner's direction (binding)

- **Frontend.** One shared, open G2P engine with small modular language packs. It is reusable independently of the
  TTS model, including for phonetic ASR.
  - Licences: MIT for the owner's engine, rules and tables; CC0 / CC BY data where suitable.
  - Compatible permissive third-party resources are allowed, keeping their own licence and attribution.
  - Licences are verified per file.
  - No restricted tables are copied, and no third-party material is relabelled as the owner's own.
  - Provenance is kept per language.
- **Engine features:**
  - contextual rules, digraphs, exceptions, morphology hooks, optional lexica;
  - UPB-relevant distinctions: secondary articulations, clicks, implosives, ejectives, aspiration, quantity, stress,
    tone;
  - explicit markers for unresolved ambiguity instead of invented phonetics;
  - feature-v2 compatibility, with a collision audit.
- **Maturity levels per language:** experimental → structurally validated → phonologically reviewed → acoustically
  validated → training validated.
- **No perfect coverage before research.** The frontend serves the UPB alpha / beta and universal-backbone research.
  It must not become a long infrastructure detour.

## Questions

1. **Effort reduction.** How much of your estimated effort (345–611 h African, 280–492 h other) can be automated or
   avoided? Quantify per mechanism:
   - shared rule modules and language-family inheritance: Bantu / Nguni, Sotho-Tswana, Kwa / Volta-Niger tone
     handling, Chadic, Cushitic / Semitic Ge'ez, Berber, Romance, Slavic;
   - existing permissive resources: Epitran MIT maps and any other MIT / Apache / CC0 / CC BY G2P assets you are
     confident about; say which to verify;
   - automated validation: WikiPron and FLEURS agreement as measurement only, plus fixture generation;
   - AI-assisted drafting with human or native review only where it matters (tone, exceptions);
   - reusing the existing eight untrained tables.

   Give revised hour ranges, the irreducible human (native-review) hours, and what must not be automated.
2. **A concrete first batch of 16–20 strategic donor languages.** Rank them by:
   - acoustic and articulatory diversity contributed, as marginal coverage over Mixed23's 23 languages plus Kabyle /
     Arabic / Tamil;
   - available permissively licensed speech, in hours and speakers (state "verify" where needed);
   - practical G2P readiness: existing table, family inheritance, script.

   For each language give:
   - the contrasts it adds;
   - the data source and licence-to-verify;
   - the table status and effort after the reductions;
   - its maturity target for a first pilot.

   Show the set-cover rationale: which contrasts the batch covers that the current languages do not, and which remain
   uncovered.
3. **Engine architecture.** A minimal modular design for the engine and language-pack format, building on the existing
   rule_g2p / RuleG2P / rewrites:
   - pack schema: rules, context conditions, exceptions, lexicon hook, ambiguity markers, provenance block, maturity
     level, tests / fixtures;
   - inheritance mechanism.

   State what to build now (days, not weeks) versus later.
4. **Risks:** licence traps, dialect / variety choices, data with transcripts that do not match the audio, and tone
   orthographies that do not mark tone.

## Deliverables (in your working directory)

- `EFFORT_AND_BATCH1.md`
- `BATCH1.tsv`, with columns: rank, lang, iso, family, new_contrasts, data_source, est_hours_speech, licence_to_verify,
  table_status, effort_hours_after_reduction, native_review_hours, pilot_maturity_target
- `ENGINE_DESIGN.md`
