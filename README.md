# UPB — Universal Phonetic Backbone

Research code and records for a shared phonetic backbone for speech synthesis: one compact model that acquires
phonetic capabilities from real speech, keeps them, composes them into combinations it was never trained on, and
reuses them across languages and voices, without extra inference-time modules or per-language models.

Repository: https://github.com/mynah-org/upb · Licence: MIT for the original code (`LICENSE`, `THIRD_PARTY.md`).

Status: research. Nothing here is a released model. Results are stated with their evidence class in `FINDINGS.md`.

## Architecture in one paragraph
A pretrained flow-matching TTS backbone (Pocket TTS FlowLM, the present experimental foundation) is conditioned by
our phonetic text encoder (`upbn/encoder.py`) instead of text pieces. The encoder maps each IPA segment to a
feature vector (schema `upbn/schema_v3.py`: core articulatory lane, modifier lane, tone, state) and has four arms
that are each other's controls: `atomic_fixed` (one row per segment), `flat_v2` (features through an MLP),
`hybrid_v3` (additive core + gated modifier lane + low-rank interaction) and `hybrid_v3_shuffled` (features assigned
to the wrong segments). Parents are pretrained on seven languages; a capability is then ACQUIRED from a donor
language in a short continuation with replay (`upbn/acquire3.py`) and read with calibrated phonetic probes.
More: `docs/architecture.md`.

## Quickstart
```
python3 -m pytest -q tests/test_relational_shuffle.py tests/test_holdouts.py      # pure tests, no model needed
python3 reviews/20261210_neon_r3_audit/build_ledger.py                            # rebuild and check the audit ledger
```
Everything that loads weights, audio or data runs on the lab machines through job queues: `docs/dgx.md`.

## Map
| read | for |
|---|---|
| `AGENTS.md` | rules and session procedure for agents (start here) |
| `STATE.md` | what is running, blocked, next |
| `PLAN.md` | prioritised research milestones |
| `FINDINGS.md` | established results, limits, open questions |
| `docs/INDEX.md` | all detailed documentation |

## Related projects
- No weights, audio or datasets are in this repository (`docs/reproducibility.md`).
- **mynah-s2s** — composable speech-to-speech runtime (https://github.com/mynah-org/mynah-s2s). It does not contain UPB.
- **STIT** — speech training integrity and evaluation toolkit (https://github.com/mynah-org/mynah-stit); UPB's
  measurements are built on it or are candidates to move into it (`docs/evaluation.md`).
- Model and checkpoint releases, when any, go to Hugging Face under the owner's explicit decision; none exists for UPB.
