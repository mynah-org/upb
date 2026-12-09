# Independent review: G2P / phonemic rule tables for a multilingual phoneme TTS and its phonetic-feature encoder

You are an independent phonetician and ML engineer. Review the author's own G2P rule tables (MIT) and the relabelling
of the training data done with them. Judge each language on its own phonology and orthography. Do not take the
earlier labels or the author's choices as ground truth.

## Rules

- Read-only outside your working directory (`out/`).
- No network, no models.
- `python3` standard library only. You may run `code/rule_g2p.py` / `code/ipa_words.py` and the segmenter in
  `code/upb_phonetics.py` on the provided tables and samples.
- Cite files and give concrete word examples.
- Label each finding: ERROR (wrong phonology or orthography reading), INCONSISTENCY (with another table or the feature
  segmenter), CONVENTION (a defensible choice worth recording), or OK.

## Material (`../evidence/`)

- **`tables/`:** every rule table (`<lang>.csv`, spelling → IPA, longest match left to right), optional
  `<lang>.rewrites.json` (regex rewrites applied after the rules) and `README.md`.
  - Trained languages: zu, xh, sn, yo, ha, lg, rw, sw, am.
  - Untrained: ny, ig, wo, ln, nso, ff, kam, umb.
- **`code/`:**
  - `rule_g2p.py`: the rule engine.
  - `ipa_words.py`: the production pipeline (`RuleG2P`: rules → rewrites → clean; `words_of`).
  - `relabel_all.py`: the relabel, with symbols the feature segmenter cannot read filtered out.
  - `upb_phonetics.py`: the phonetic-feature segmenter / feature table of the UPB encoder (feature versions 1 and 2).
  - `upb_check.py`, `inv_diff.py`: the checks that were run.
  - `kab_g2p.py` + `kab_orthography_rules.json`: the Kabyle rule G2P (experimental).
  - `ar_g2p.py`: the Arabic G2P (experimental).
  - `g2p_reference.py`: the cross-check reference G2P.
- **`samples/sample_<lang>.jsonl`:** 250 random training utterances per trained language, with `orthography`,
  `old_label` (the labels the released checkpoints were trained on: earlier G2P, or espeak-ng for sw / am) and
  `new_label` (from the tables now).
- **`reports/RELABEL_REPORT.json`:** per-language word agreement between old and new labels over the full training
  manifest, plus table hashes.
- **Tamil (experimental)** is labelled with espeak-ng, plus one manual correction: geminate alveolar written as a
  retroflex, 714 tokens. No table exists. Kabyle and Arabic use the rule G2Ps above.

## Questions

1. **Per trained language** (zu xh sn yo ha lg rw sw am):
   - Is the table a correct reading of the standard orthography?
   - List concrete errors and missing rules: digraphs, prenasalised stops, clicks and their accompaniments, implosives
     and ejectives, tone and vowel marks, length, syllabic nasals, apostrophes, loanword letters, numerals.
   - Is the new label better or worse than the old one on the sample? Name the systematic differences.
2. **Feature-encoder compatibility.** Do all symbols produced parse into sensible segments and features with
   `upb_phonetics.py` (v1 and v2)?
   - Check for: unknown characters; tie bars; click prefixes ᵑ / ᶢ; tone letters; length; stray symbols; segments
     whose feature vectors are degenerate or collide across different phones.
   - Are symbol conventions consistent across the tables (e.g. ɡ vs g, t͡ʃ vs tʃ, ɾ vs r, ʼ)?
3. **Experimental G2Ps.** Do Kabyle and Arabic (and Tamil via espeak-ng) look sound for the contrasts the research
   relies on? Those are q|k, ħ|h, ʕ, emphatics tˤ / sˤ / zˤ / ðˤ, and Tamil retroflexes ɖ ʈ ɳ ɭ ɻ.
4. **The eight untrained tables:** are they ready for a first training, and what must be fixed first?
5. **Priority list** of fixes, ordered by impact on training labels (token counts), with exact table edits where
   possible.

## Deliverables (in your working directory)

- `G2P_REVIEW.md`: answers to 1–5, one section per language.
- `G2P_FIXES.tsv`, with columns: lang, rule_or_symbol, current, proposed, label, est_tokens_affected, evidence.
