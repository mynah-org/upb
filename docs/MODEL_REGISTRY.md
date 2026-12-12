# Model registry (2026-12-12)

One line per model that matters. Classes: `GENEALOGY_AND_RELEASE_ROADMAP.md`. Paths are relative to the worker's
home; `$R9` = `fable-upb-staging/regression/upb_native_r9`. A hash named "index" is the sha256 in the checkpoint's
index file beside it (`checkpoint_N.json`).

## Foundation
| model | where | identity |
|---|---|---|
| OSS English Pocket TTS, 24 layers | `upb-runtime/foundation/english24l/` on both workers (hard links to the hub cache files) | `kyutai/pocket-tts` revision `db04f0e`, `languages/english_2026-09_24l`; `model.safetensors` sha256 `778b53db…9f9a`, `tokenizer.json` `f498428e…6687` |

## Current UPB (UPB-native, seven languages cs en hi it sw xh yo)
| model | class | status | where (final checkpoint) | evidence |
|---|---|---|---|---|
| **W2-HYBRID** (hybrid parent 1, 8,000 steps) | RESEARCH_ANCHOR **candidate** | not a release; not yet confirmed as anchor by the owner | worker 1: `$R9/runs/W2-HYBRID/train/checkpoint_008000.pt` | held-out zˤ and sˤ marking replicated on three acquisition seeds; causal table; `FINDINGS.md` |
| **W2-HYBRID-P2** (hybrid parent 2) | alternative anchor candidate | independent parent | worker 1: `$R9/runs/W2-HYBRID-P2/` | held-out zˤ 0.78 (one seed) |
| **W2-FLAT** (flat parent) | control anchor | control | worker 2: `$R9/runs/W2-FLAT/train/checkpoint_008000.pt` (copies on worker 1 under `FROM-PEER`) | held-out zˤ 0.06 / 0.23 / 0.12 |
| REL1, REL2 (relational parents) | EXPERIMENTAL | verdict INCONCLUSIVE | gap-cycle `runs/PARENT/` | readout sections 19-21 |
| W2-ATOMIC, W2T-FLAT, W2-SHUF, W2B-FLAT, W2H-FLAT | EXPERIMENTAL | baselines and historical controls | `$R9/runs/` | reports of 9-11 December |
| acquisition arms (`ACQ-*`, `R10-*`: seen, held-out XZ / XJ / XZS / XQ, seeds 2-3, controls) | EXPERIMENTAL | each holds ONE acquisition; stop head regressed | `$R9/runs/<ARM>/train/checkpoint_001000.pt` (final only; intermediates named by a record are kept, the others were removed on 2026-12-12) | `reviews/20261211_evening/NIGHT_READOUT.md` |

No STABLE_RELEASE exists for current UPB. "Universal10" is a goal, not an artifact.

## Legacy generations (not resumed; retention proposal in the roadmap, section 7)
| model | published | local | identity |
|---|---|---|---|
| EU14 (`recipe_eu` s9@15000) | `pocket-tts-phonemes-multilang` revision `7066fc3` | `frankenstein-lab/phon/frozen/eu14-s9-15000/` | published `model.safetensors` sha256 `1049b3ed…2061` = local file (verified 2026-12-12) |
| AFR7 (`recipe_africa` a6@11000) | `pocket-tts-phonemes-africa` revision `8169de4` | `frankenstein-lab/phon/frozen/africa-a6-11000/` | sha256 `d938c4d1…c9bd` = local file (verified 2026-12-12) |
| Mixed23 N@14250 (inference weights) | `pocket-tts-phonemes-multilang` branch `v3-wip` @ `56a57cf`, tag `v3-mixed23-n-14250` @ `ebb705d` | `frankenstein-lab/phon/hf_upload_v3_wip_20261129/model.safetensors`; training state: the step-14250 files kept under `langemb_exp` and `g2p_microtrain` | sha256 `08d0698a…0d7e` = local file (verified 2026-12-12) |
| Mixed references R2@13000, B2@10000 (`v3_060`) | NOT published | `frankenstein-lab/phon/v3_060/` (hard-linked milestones, `candidates_20261126/`) | unique unpublished models; backbone of the pre-R9 experiments in the protected archive |
| per-language deltas | `pocket-tts-deltas` revision `d831bfd` | — | published |
