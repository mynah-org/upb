# Final G2P source compatibility — DGX2

The final-source compatibility cell used the existing AMX checkpoint-label panel and did not repeat training or claim adaptation.

- queue item: `W2-G2PX-FINAL-AMX-8AD6138-R3`
- run: `W2-G2PX-FINAL-AMX-8AD6138-R3-20261205T133011Z`
- source: `mynah-s2s` `8ad6138136a0fd9009a15b85072e7cf22600b9dc`
- STIT source identity: `/home/gabriele/fable-upb-staging/stit-baselines/986d853/source_identity_final.json`
- result SHA-256: `00929531a47b97b368e380be7cb93c29d519b32523f9ca8619dff02ecc2eb09f`
- artifact state: `READY`; queue verification: `verified=true`; raw status: `COMPLETE`

Artifact check: 160 expected wavs and 160 observed wavs; 160 report rows; `AXO/amx_s5`, `AXO/amx_s6`, `AXN/amx_s5`, and `AXN/amx_s6` all complete. The run left no GPU process.

Two earlier bounded attempts are retained as technical-failure evidence: first, the final bundle shadowed the legacy evaluator and lacked `batch_seed`; second, the isolation omitted the legacy `labs/phoneme_tts` module path. R3 explicitly separated legacy helpers/evaluator from the final `ipa_words` implementation and passed.
