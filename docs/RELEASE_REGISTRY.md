# Release registry (what is public, what is prepared; updated 2026-12-15)

Hub repositories are named without the account. Published revisions were verified file by file when they were made
(`docs/history/NEXT_LOG.md`, 2026-12-02) and the legacy model files again on 2026-12-12 (`docs/MODEL_REGISTRY.md`).

| tag / revision | generation | what | repository on the hub | status | research anchor | card / manifest |
|---|---|---|---|---|---|---|
| `v1-eu14-s9-15000` (`a76c91dc`; model file as `7066fc3`) | legacy phoneme line | EU14, 14 languages, tokenizer frontend 1 | `pocket-tts-phonemes-multilang` | PUBLISHED | s9@15000 + optimizer kept (machine 1) | on the hub |
| `8169de4` | legacy phoneme line | AFR7, 7 African languages | `pocket-tts-phonemes-africa` | PUBLISHED | a6@11000 kept (machine 2) | on the hub |
| `v3-mixed23-n-14250` (`ebb705d`), branch `v3-wip` (`56a57cf`) | legacy phoneme line | Mixed23, 23 languages, frontend 2 | `pocket-tts-phonemes-multilang` | PUBLISHED | step-14250 training files kept | on the hub |
| **`v0.1.0`** (`155e5a7c`; card corrected on `main` 2026-12-03) | **UPB G0** | UPB encoders `upb-23` (recommended), `upb-23-seed2`, `upb-7`, two research holdout encoders; they drive the FROZEN Mixed23 backbone `v3-mixed23-n-14250`; minimal inference script | `pocket-tts-upb` | **PUBLISHED 2026-12-02** (research preview) | encoder training states: lab tree of 2 December (not a resumable UPB-native anchor) | on the hub; staged copy `fable-upb-staging/release/pocket-tts-upb` on machine 1 |
| `v0.2.0-preview.1` | **UPB G1 (W2-HYBRID)** | UPB-native: backbone trained with the hybrid encoder; 7 languages in training, 4 supported by the evaluator (cs en it sw) | `gabrione/pocket-tts-upb`, tag `v0.2.0-preview.1` | **PUBLISHED 2026-12-14** (Hub commit `846c73a40092692f89363f4965b639d8d3119a52`; 41/41 file hashes verified against approved staging SHA `fda2a949…f04b`; G0 `v0.1.0` unchanged; listening pack remains separate; companion Reproducibility Pack verified separately) | W2-HYBRID, index sha256 `0eedf70c…29e5` (`docs/MODEL_REGISTRY.md`) | `releases/v0.2.0-preview.1/` + `REPRODUCIBILITY_PACK.md` |
| `v0.2.0-preview.1-repro.1` | G1 reproducibility companion | Metadata-only G1-original/G1-recovered source catalog, rights matrix, sidecars, STIT receipts and deterministic verifier; no weights/audio/raw transcript | `gabrione/pocket-tts-upb`, companion path `reproducibility/v0.2.0-preview.1-repro.1/` | **PUBLISHED 2026-12-14** (Hub commit/tag `9f5c9669ef7128ae61d4e07bd7ded082bedb8f7c`; downloaded pack reverified; base G1 unchanged) | G1-original pool `44005561…bd09`; historical-DGX source dependency explicitly declared | `REPRODUCIBILITY_PACK.md`, `SOURCE_CATALOG.json`, `RIGHTS_MATRIX.json` |
| `v0.2.0-preview.2-rev3` | **UPB A0/A1 incremental preview** | A0 root recommended conservative default; A1 named typed-boundary experimental variant; G1-original unchanged | `gabrione/pocket-tts-upb`, tag `v0.2.0-preview.2-rev3` | **PUBLISHED 2026-12-15** (Hub commit `fa1fa08a204b25dcb9e4ce67295d7293c9711d5c`; 17/17 files and all manifest/checksum hashes verified on the remote revision before tag creation and again through the tag; final card includes `Dataset & Sources`) | matched A0/A1 8,000-step derivatives from the G1 population; model hashes are in the Hub `RELEASE.json` | `releases/v0.2.0-preview.2/README.md` (local receipt); `RELEASE.json`, `SHA256SUMS`, `DATA_LICENCES.md` on Hub |

Current research anchor: W2-HYBRID (G1). Next generation (G2): not started; its design depends on cycle NC1
(`docs/NEXT_CYCLE.md`). What each generation can do as a TTS model: `docs/MODEL_CAPABILITY.md`.

The immutable Hub revisions `v0.2.0-preview.2`, `v0.2.0-preview.2-rev1` and
`v0.2.0-preview.2-rev2` are preserved historical A0/A1 uploads. `rev3` is the
canonical preview because its final card includes the required dataset/source
provenance and its release-integrity sequence was verified before tag creation.
