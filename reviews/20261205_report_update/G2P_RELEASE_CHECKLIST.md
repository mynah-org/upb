# Independent G2P release checklist — local preparation

- [x] Inventory: v1 frozen; v2 contains `zu xh sn yo ha lg rw sw am` plus experimental `ny ig wo ln nso ff kam umb`.
- [x] Preserve per-pack provenance and ambiguity files for the clean-room packs.
- [x] Version the new `sw.post.json` and `am.post.json` policies with the v2 tables.
- [x] Add regression fixtures for Swahili syllabic nasals/stress and Amharic ejectivity/sixth-order handling.
- [x] Run the relevant v2 suite: 826 passed.
- [x] Recover the existing matched 2,000-step adaptation, checkpoint x inference-label factorial, per-language readouts and Amharic enrichment; reconcile them by exact revision and manifest.
- [x] Re-run the full relabel on a copy of the text manifest with original word IDs, exclusion reasons and table hash (primary artifact: `mixed23_data_N_v2_3cab5b8`).
- [ ] Calibrate independent real-speech evaluators for the changed contrasts before making acoustic claims.
- [x] Verify the relevant source, data and software license records separately; do not infer output or table licensing from eSpeak-ng.
- [ ] Resolve the actual-label tokenizer warnings (148 non-NFC rows; two Hausa `j̰` byte-fallback rows) or document an accepted release policy.
- [ ] Prepare a new model manifest declaring `g2p_tables: v2` only after a matched training/evaluation run.
- [ ] Owner approval before public repository creation, tag, upload or model use.

Current status: development release candidate. The exact 3cab5b8 tables have measured, revision-specific matched
compatibility results, but the campaign is not a blanket pass: three packs pass the CER gate; three are inconclusive
without an adverse-direction label; two are inconclusive with an adverse-direction label; and `yo` fails the duration
gate. Current SW/AM postprocessors are not yet measured. No pack is yet release-validated.
