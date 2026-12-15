# UPB — Universal Phonetic Backbone

Research code and records for a shared phonetic backbone for speech synthesis: one compact model INTENDED to acquire
phonetic capabilities from real speech, retain them, compose them into combinations it was never trained on, and
reuse them across languages and voices, without extra inference-time modules or per-language models. Which of
these is shown so far, and which is not: `FINDINGS.md`.

Repository: https://github.com/mynah-org/upb · Licence: MIT for the original code (`LICENSE`, `THIRD_PARTY.md`).

Status: research. The recommended UPB-native preview is A0 in
[`v0.2.0-preview.2-rev3`](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.2-rev3/v0.2.0-preview.2-rev3);
A1 is available there as an experimental variant and G1-original remains immutable in
[`v0.2.0-preview.1`](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.1/v0.2.0-preview.1).
Results are stated with their evidence class in `FINDINGS.md`.

## Releases

| release | use | direct link |
|---|---|---|
| `v0.2.0-preview.2-rev3` / A0 | recommended conservative preview/default | [Hugging Face release](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.2-rev3/v0.2.0-preview.2-rev3) · [local receipt](releases/v0.2.0-preview.2/README.md) |
| `v0.2.0-preview.2-rev3` / A1 | experimental research variant | [A1 files](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.2-rev3/v0.2.0-preview.2-rev3/variants/a1) |
| `v0.2.0-preview.1` / G1-original | immutable reference preview | [Hugging Face release](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.1/v0.2.0-preview.1) · [registry](docs/RELEASE_REGISTRY.md) |
| `v0.2.0-preview.1-repro.1` | G1 reproducibility companion | [reproducibility pack](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.1-repro.1/reproducibility/v0.2.0-preview.1-repro.1) |

The A0/A1 release is a research preview, not a production release. Its detailed
HF card contains the `Dataset & Sources` section; the local release receipt and
the G1 companion pack provide the full hashes and reconstruction limits. The matched
seed-11 panel reduced cap hits versus G1 (`0.79%` A0, `0%` A1, `2.36%` G1),
but its long-tail rate was higher (`11.02%`, `11.81%`, `8.66%`). Human listening
was positive but exploratory and unblinded. No semantic punctuation control,
directed pause relocation, reliable stopping, universal composition or zero-shot
acquisition claim is made. A1's typed-boundary relocation test was negative for
the tested form.

## Inference

Download a release directory from the tagged Hub revision, install the pinned
requirements, and run the shipped loader from the release directory:

```bash
hf download gabrione/pocket-tts-upb --revision v0.2.0-preview.2-rev3 \
  --include 'v0.2.0-preview.2-rev3/**' --local-dir ./upb-hf
python inference/upb_tts.py --release ./upb-hf/v0.2.0-preview.2-rev3 \
  --foundation /path/to/english24l --device cpu \
  --ipa '...' --language it --voice /path/to/consented_voice.wav \
  --out ./upb-a0.wav --seed 11
```

A0 is the recommended default and uses the ordinary no-boundary input contract.
A1 requires complete typed `boundary_events` and `boundary_known` sidecars and
fails closed when they are missing. Use only consented voice prompts. The
offline comparative listening pack and its HTML index remain separate from the
Hub model files; the current local artifact is
`UPB_PROSODY_PROMPT_DIAGNOSTIC_PACK_20261215_v1.zip`.

## Architecture in one paragraph
A pretrained flow-matching TTS backbone (Pocket TTS FlowLM, the present experimental foundation) is conditioned by
our phonetic text encoder (`upbn/encoder.py`) instead of text pieces. The encoder maps each IPA segment to a
feature vector (schema `upbn/schema_v3.py`: core articulatory lane, modifier lane, tone, state) and has four arms
that are each other's controls: `atomic_fixed` (one row per segment), `flat_v2` (features through an MLP),
`hybrid_v3` (additive core + gated modifier lane + low-rank interaction) and `hybrid_v3_shuffled` (features meant to
be assigned to the wrong segments; the historical map was defective for the acquisition language, see `FINDINGS.md`). Parents are pretrained on seven languages; a capability is then ACQUIRED from a donor
language in a short continuation with replay (`upbn/acquire3.py`) and read with pair-specific phonetic probes
(marked-versus-plain detection on validated pairs only: `docs/evaluation.md`).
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
| `docs/RESEARCH_TOOLS.md` | research tools guide: coverage, profiling, selection, registry, evaluation and diagnostics |

## Related projects
- No weights, audio or datasets are in this repository (`docs/reproducibility.md`).
- **mynah-s2s** — composable speech-to-speech runtime (https://github.com/mynah-org/mynah-s2s). It does not contain UPB.
- **STIT** — speech training integrity and evaluation toolkit (https://github.com/mynah-org/mynah-stit); UPB's
  measurements are built on it or are candidates to move into it (`docs/evaluation.md`).
- Releases go to Hugging Face under the owner's explicit decision. The UPB-native A0/A1 research preview is linked
  above; the immutable G1 reference is `v0.2.0-preview.1`, and the earlier encoder-only preview is `v0.1.0`.
  Policy and registry: `docs/RELEASE_POLICY.md`,
  `docs/RELEASE_REGISTRY.md`; boundaries between the three projects: `docs/ECOSYSTEM.md`.
