# Model registry (2026-12-12)

One line per model that matters. Classes: `GENEALOGY_AND_RELEASE_ROADMAP.md`. Paths are relative to the worker's
home; `$R9` = `fable-upb-staging/regression/upb_native_r9`. A hash named "index" is the sha256 in the checkpoint's
index file beside it (`checkpoint_N.json`).

## Foundation
| model | where | identity |
|---|---|---|
| OSS English Pocket TTS, 24 layers | `upb-runtime/foundation/english24l/` on both workers (hard links to the hub cache files) | `kyutai/pocket-tts` revision `db04f0e`, `languages/english_2026-09_24l`; `model.safetensors` sha256 `778b53db…9f9a`, `tokenizer.json` `f498428e…6687` |

## Research anchors (designated by the owner on 2026-12-12; a research designation, NOT a release)
| role | model | final checkpoint (worker's home relative) | sha256 recorded in its index | configuration (sha256 of `train/config.json`) |
|---|---|---|---|---|
| **primary research anchor** | **W2-HYBRID** (hybrid parent 1, `hybrid_v3`, 8,000 steps) | worker 1: `$R9/runs/W2-HYBRID/train/checkpoint_008000.pt` | `0eedf70c4b1b3787da149231d6212bb2565af620a93c38d9b402fb108da429e5` | `3df57abd4c699d9e4bb21cbce75548f7e93eeaa0c19bec11c918bbab048c1b8f` |
| independent alternative | **W2-HYBRID-P2** (hybrid parent 2, `hybrid_v3`) | worker 1: `$R9/runs/W2-HYBRID-P2/train/checkpoint_008000.pt` | `d6dd111cb20a2064ec4ab52d35b658f09f0a8ca775cfc247eead2adf547b3f51` | `74ca6fa6fb4e2fbe92c4235a9505aecb1d489fc2160fc9b2650984938c2b1d64` |
| scientific control | **W2-FLAT** (flat parent, `flat_v2`) | worker 2 and worker 1: `$R9/runs/W2-FLAT/train/checkpoint_008000.pt` | `43d2872375e1b62207e79c444453b6e6bb0d0cb758b65de4e774e038d5e19c26` (same on both workers) | `210d79c10b04b730bcda348eed4e1c9bb1692cf63a08b8f4c522f22a62d47354` |
On worker 2 the primary anchor is a verified peer copy at `$R9/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt` (companion `checkpoint_008000.json`; no `train/` level): a specification written for one worker does not run unchanged on the other (cold-start phase 2, gap 1).

All three start from the foundation above, are trained on seven languages (cs en hi it sw xh yo) and are kept as
FULL resumable checkpoints with their trajectories (never reduced to snapshots, never touched by cleanups). The
hashes are the ones written by the trainer at save time; re-hash the file before a campaign that starts from it.
What the anchor is validated for: modifier MARKING of held-out emphatic sibilants (three acquisition seeds; second
parent for zˤ) with a causal account. What it is NOT validated for: complete phoneme realisation (base identity),
core-lane composition (held-out q fails), retention after a second acquisition, stopping after a continuation,
access from other voices (`FINDINGS.md`, `NEXT_CYCLE.md`).

## Other current models (UPB-native)
| model | class | status | where | evidence |
|---|---|---|---|---|
| REL1, REL2 (relational parents) | EXPERIMENTAL | verdict INCONCLUSIVE | `$R9/runs/W2-REL1`, `W2-REL2` (worker 1) | readout sections 19-21 |
| W2-ATOMIC, W2T-FLAT, W2-SHUF, W2B-FLAT, W2H-FLAT | EXPERIMENTAL | baselines and historical controls | `$R9/runs/` | reports of 9-11 December |
| acquisition arms (`ACQ-*`, `R10-*`: seen, held-out XZ / XJ / XZS / XQ, seeds 2-3, controls) | EXPERIMENTAL | each holds ONE acquisition; stop head regressed | `$R9/runs/<ARM>/train/checkpoint_001000.pt` (final only; intermediates named by a record are kept) | `reviews/20261211_evening/NIGHT_READOUT.md` |

Retained artifact of a NEW finished arm (from 2026-12-12): a verified snapshot with `retention.json` beside it
(original sha256, snapshot sha256, identity proof): `STANDALONE.md`.

No STABLE_RELEASE exists for current UPB. "Universal10" is a goal, not an artifact.

## UPB generation 0 (published research preview; added to this registry on 2026-12-12 — it had been left out)
| model | published | local | identity |
|---|---|---|---|
| UPB encoders over frozen Mixed23: `upb-23` (23 languages, recommended), `upb-23-seed2`, `upb-7`, strict-holdout factorised and shuffled | hub repository `pocket-tts-upb`, tag `v0.1.0` (`155e5a7c`) | staged copy `fable-upb-staging/release/pocket-tts-upb` (machine 1) with `manifest.json`, `SHA256SUMS` | `upb-23` encoder sha256 `3ee5890f…f0b7`; backbone = Mixed23 `08d0698a…0d7e`; phone error over 23 languages 0.345 against the backbone's own 0.349 (its card) |

## Legacy generations (not resumed; retention proposal in the roadmap, section 7)
| model | published | local | identity |
|---|---|---|---|
| EU14 (`recipe_eu` s9@15000) | `pocket-tts-phonemes-multilang` revision `7066fc3` | `frankenstein-lab/phon/frozen/eu14-s9-15000/` | published `model.safetensors` sha256 `1049b3ed…2061` = local file (verified 2026-12-12) |
| AFR7 (`recipe_africa` a6@11000) | `pocket-tts-phonemes-africa` revision `8169de4` | `frankenstein-lab/phon/frozen/africa-a6-11000/` | sha256 `d938c4d1…c9bd` = local file (verified 2026-12-12) |
| Mixed23 N@14250 (inference weights) | `pocket-tts-phonemes-multilang` branch `v3-wip` @ `56a57cf`, tag `v3-mixed23-n-14250` @ `ebb705d` | `frankenstein-lab/phon/hf_upload_v3_wip_20261129/model.safetensors`; training state: the step-14250 files kept under `langemb_exp` and `g2p_microtrain` | sha256 `08d0698a…0d7e` = local file (verified 2026-12-12) |
| Mixed references R2@13000, B2@10000 (`v3_060`) | NOT published | `frankenstein-lab/phon/v3_060/` (hard-linked milestones, `candidates_20261126/`) | unique unpublished models; backbone of the pre-R9 experiments in the protected archive |
| per-language deltas | `pocket-tts-deltas` revision `d831bfd` | — | published |
