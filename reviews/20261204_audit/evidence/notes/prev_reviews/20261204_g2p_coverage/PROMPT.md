# Planning question: own G2P / phonemic tables for every African language we may train, plus the missing others

Context: a multilingual phoneme TTS plus a phonetic-feature encoder (UPB). Training labels are IPA produced by G2P.
The owner wants every phonemic table used for training to be either:
- their own work (MIT), or
- derived from sources whose licence clearly allows commercial use and modification (MIT, Apache-2.0, BSD, CC0,
  CC BY).

Share-alike or non-commercial sources must be flagged.

You reviewed the existing tables in the previous review (`../evidence/PREVIOUS_G2P_REVIEW.md`).

## Material (`../evidence/`)

- `tables/`: current own tables (zu xh sn yo ha lg rw sw am, plus untrained ny ig wo ln nso ff kam umb), with
  README.
- `code/`:
  - the rule engine and production pipeline;
  - the UPB feature segmenter (`upb_phonetics.py`);
  - the Kabyle and Arabic G2Ps.
- `DONOR_ATLAS.md`: the strategic donor-language atlas, if present.

The European and Asian languages (de en es fr it nl pl pt cs ru tr et hi ko, Tamil) currently use espeak-ng
(GPL-3.0), run as an external tool.

## Rules

- No network.
- Answer from your knowledge.
- Label each claim CONFIDENT / LIKELY / VERIFY. Licences in particular must be confirmed against the source before use.

## Questions

1. **Which languages.**
   - (a) African languages for which openly licensed speech data exists in usable amounts: FLEURS, Common Voice,
     other CC0 / CC BY corpora. List them with the data source and an approximate hours scale.
   - (b) The subset that matters for phonetic variety: clicks, implosives, ejectives, tone, labial-velars, emphatics,
     uvulars / pharyngeals, prenasalised stops, ATR vowel harmony.

   Give the count for (a) and for (b).
2. **For each language:**
   - orthography regularity: how well a rule table can work;
   - what a rule table cannot capture, such as unwritten tone or length, or non-Latin scripts (Ge'ez, Arabic script,
     Tifinagh, N'Ko, Vai);
   - the needed extras: lexicon, morphology, diacritisation.
3. **Sources to build or validate tables, with their licence and what they allow:**
   - Epitran maps (MIT);
   - WikiPron (code Apache-2.0; data from Wiktionary under CC BY-SA);
   - Wikipedia IPA help pages (CC BY-SA);
   - PHOIBLE (CC BY-SA);
   - Glottolog (CC BY);
   - Omniglot (copyrighted);
   - espeak-ng data (GPL);
   - CharsiuG2P / other neural G2Ps and their training data;
   - grammars;
   - the owner's own work from public spelling conventions.

   Explain the difference between copying data, deriving rules and using a source only to measure, and which of these
   keeps a table MIT-clean.
4. **The other languages.** Should the owner also replace espeak-ng with their own tables for any European or Asian
   language? Consider the licence (GPL tool output versus redistributing the tool), quality, and the languages where
   espeak-ng is weak. Which are cheap (Spanish, Italian, Turkish, Czech, Polish) and which are hard (English, French,
   Russian stress, Hindi schwa deletion, Korean)?
5. **Effort.**
   - Hours per language, tiered: regular Latin orthography / needs a lexicon / non-Latin script / tone.
   - The validation protocol per table: WikiPron broad agreement, an FLEURS transcript cross-check, a native-speaker
     spot check, a small training run plus phone-recogniser PER.
   - The total for the African set and for the "others" set, assuming one engineer plus an AI assistant.
   - What can be automated.
6. **A concrete plan:** ordered batches, the first batch chosen for phonetic variety per hour, deliverables, and
   decision rules.

## Deliverables (in your working directory)

- `G2P_COVERAGE_PLAN.md`
- `LANGUAGES.tsv`, with columns: lang, iso, family, data_source, approx_hours, script, orthography_regularity,
  phonetic_value, table_status (own / missing), table_effort_hours, extra_needed, licence_notes.
