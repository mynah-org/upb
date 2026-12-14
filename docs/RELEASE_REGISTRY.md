# Release registry (what is public, what is prepared; updated 2026-12-12)

Hub repositories are named without the account. Published revisions were verified file by file when they were made
(`docs/history/NEXT_LOG.md`, 2026-12-02) and the legacy model files again on 2026-12-12 (`docs/MODEL_REGISTRY.md`).

| tag / revision | generation | what | repository on the hub | status | research anchor | card / manifest |
|---|---|---|---|---|---|---|
| `v1-eu14-s9-15000` (`a76c91dc`; model file as `7066fc3`) | legacy phoneme line | EU14, 14 languages, tokenizer frontend 1 | `pocket-tts-phonemes-multilang` | PUBLISHED | s9@15000 + optimizer kept (machine 1) | on the hub |
| `8169de4` | legacy phoneme line | AFR7, 7 African languages | `pocket-tts-phonemes-africa` | PUBLISHED | a6@11000 kept (machine 2) | on the hub |
| `v3-mixed23-n-14250` (`ebb705d`), branch `v3-wip` (`56a57cf`) | legacy phoneme line | Mixed23, 23 languages, frontend 2 | `pocket-tts-phonemes-multilang` | PUBLISHED | step-14250 training files kept | on the hub |
| **`v0.1.0`** (`155e5a7c`; card corrected on `main` 2026-12-03) | **UPB G0** | UPB encoders `upb-23` (recommended), `upb-23-seed2`, `upb-7`, two research holdout encoders; they drive the FROZEN Mixed23 backbone `v3-mixed23-n-14250`; minimal inference script | `pocket-tts-upb` | **PUBLISHED 2026-12-02** (research preview) | encoder training states: lab tree of 2 December (not a resumable UPB-native anchor) | on the hub; staged copy `fable-upb-staging/release/pocket-tts-upb` on machine 1 |
| `v0.2.0-preview.1` | **UPB G1 (W2-HYBRID)** | UPB-native: backbone trained with the hybrid encoder; 7 languages in training, 4 supported by the evaluator (cs en it sw) | `pocket-tts-upb` (owner's decision 2026-12-12: own versioned directory and tag; `v0.1.0`, existing files and default branch unchanged) | **CANDIDATE — NOT PUBLISHED: refreshed owner listening and exact-file approval remain open** (2026-12-14: EMA chosen over raw by measurement, refreshed pack has 12 rows/24 default renders with CC0 prompts, no punctuation-split; decision report `releases/v0.2.0-preview.1/DECISION.md`; procedure `docs/RELEASE_PROCESS.md`) | W2-HYBRID, index sha256 `0eedf70c…29e5` (`docs/MODEL_REGISTRY.md`) | `releases/v0.2.0-preview.1/` |

Current research anchor: W2-HYBRID (G1). Next generation (G2): not started; its design depends on cycle NC1
(`docs/NEXT_CYCLE.md`). What each generation can do as a TTS model: `docs/MODEL_CAPABILITY.md`.
