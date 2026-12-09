# Review: five independently implemented G2P language packs (zu, yo, ha, lg, rw)

Act as an independent phonologist and reviewer.

The packs were written in clean-room conditions from public linguistic facts, for a phoneme TTS plus phonetic-feature
encoder (UPB, feature version 2). Judge them on phonological and orthographic correctness, on the expressiveness the
UPB encoder needs, and on whether the ambiguity documentation is honest.

## Material (`../evidence/`)

- `packs/<lang>/`: `<lang>.csv`, `<lang>.pre.json`, `PROVENANCE.md`, `AMBIGUITY.md`, `fixtures.tsv` and tests.
- `packs/tools/`: the pack tools.
- `packs/REPORT.md`
- `rule_g2p.py`: the engine.
- `upb_phonetics.py`: the segmenter.
- `CHECKLIST.md`: the earlier review points.

## Rules

- No network.
- `python3` standard library only; you may run the engine and the tests.
- Label each finding ERROR / CONVENTION / OK, with word examples.

## Questions

1. Per language: errors in rules, contexts or fixtures. Pay particular attention to the documented decisions:
   - Zulu: ejective plain stops; ʱ only where slack voice is contrasted; the um- syllabic nasal.
   - Yoruba: mid-tone policy; syllabic-nasal place.
   - Hausa: ɽ, ɸ, j̰ for ƴ, kʷ / kʲ.
   - Luganda: implicit length before NC and after C + glide; ng'.
   - Kinyarwanda: Cʷ / Cʲ versus surface stop insertion; ç for shy; β.
2. Are the PROVENANCE and AMBIGUITY files adequate and truthful? Is anything asserted that the spelling cannot
   support?
3. UPB v2: any degenerate segments, unknowns, or contrasts lost in feature space?
4. Should any of these be blocking issues for a matched micro-training test? Separate those from items that can wait
   for native review.

## Deliverables

- `PACK_REVIEW.md`
- `PACK_FIXES.tsv`, with columns: lang, rule, current, proposed, label, blocking (yes/no), evidence.
