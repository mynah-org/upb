# Release policy and checkpoint lifecycle (2026-12-12; publication status is authoritative in `docs/RELEASE_REGISTRY.md`)

UPB has two objectives that are judged separately:
- **A. A usable multilingual phonetic TTS model** (supported languages, quality, reliability, runtime).
- **B. Universal, compositional, incrementally acquired phonetic capabilities** (research).
A failed held-out composition experiment (B) does not make a model unsuitable for its supported languages (A), and
an experimental preview does not wait for B. Conversely a preview never claims B.

## Artifact classes (the same for every agent; `docs/GENEALOGY_AND_RELEASE_ROADMAP.md` section 1 is the retention rule)
| class | what | kept as | lifetime |
|---|---|---|---|
| PUBLIC RELEASE — stable or experimental preview | an inference export under an immutable tag, with its card | published files + a local verified copy | permanent; a superseded release stays downloadable under its tag |
| RESEARCH_ANCHOR | the full resumable checkpoint a generation is developed from (weights, EMA, optimizer, trajectory) | full file, both workers where possible, never reduced | until the NEXT generation's anchor has passed its regression gates and the owner retires it |
| SCIENTIFIC CONTROL | alternative parents (second parent, flat control) | full file | as long as the generation is the current one |
| EXPERIMENTAL ARM | acquisition, ablation, diagnostic | snapshot + `retention.json` after its readouts (`standalone/retain.py`); generated audio as FLAC | until its findings are consolidated in `FINDINGS.md`; then removable by the verified manual procedure |
| ROLLING RECOVERY CHECKPOINT | intermediate saves of a long run | only while the run is active | removed when the run's final checkpoint is verified |
Scientific evidence (readouts, tables, manifests, hashes, decisions) is never retired with the weights.

## Versioning (reconciled with what is already public)
Public today (`docs/RELEASE_REGISTRY.md`, `docs/MODEL_REGISTRY.md`):
- the phoneme models with their own tokenizer frontend, repository `pocket-tts-phonemes-multilang` (tags
  `v1-eu14-s9-15000`, `v2`, `v3-mixed23-n-14250`; branch `v3-wip`) and `pocket-tts-phonemes-africa`;
- **the UPB repository on the hub, `pocket-tts-upb`, tag `v0.1.0`** (published 2026-12-02 with the owner's GO):
  UPB phonetic encoders (`upb-23`, `upb-23-seed2`, `upb-7`, two research holdout encoders) that drive the FROZEN
  Mixed23 backbone. That is generation 0 of UPB.
UPB-native models (backbone trained with the UPB encoder from the open English foundation, R9 / R10) are generation
1. `v0.2.0-preview.1` is the immutable published G1 research preview; numbering continues the UPB repository's line:
- Generation: `G<n>` = one research anchor and what is derived from it. **G0** = encoders on frozen Mixed23
  (`v0.1.x`). **G1 = W2-HYBRID** (seven languages, `hybrid_v3`, trained backbone) = `v0.2.x`. A later consolidated
  anchor is G2 = `v0.3.x`. `v1.0.0` is reserved for the first STABLE release.
- Tag: `v0.<generation+1>.<patch>[-preview.<k>]`, e.g. **`v0.2.0-preview.1`** for the first G1 preview. `preview` =
  experimental: supported-language synthesis measured, limitations listed, no claim of composition or production
  readiness. Without `preview` and below 1.0 = research release with every preview gate met.
- A tag is immutable: a correction is a new tag; the card of the old one gets a pointer. Branches are not releases.
  The repository's default branch keeps pointing at `v0.1.0`'s content until the owner decides to move it: G1 needs
  another loader (its own backbone), so an unpinned download must not change under existing users (the rule that
  was applied to Mixed23 on 2026-12-02). G1 files live under their own directory in the repository.
- The patch number changes when the same anchor gains an export, a stop-head refit or a card correction that
  changes behaviour.

## What every selected generation keeps (release manifest: `releases/<tag>/RELEASE.json`)

The permanent Dataset Reproducibility Contract is specified once in `docs/reproducibility.md` and is binding for
every authoritative data/model evolution. This policy adds only the release-specific retention and approval gates.

1. Inference-ready export (file names, sizes, sha256) and the procedure that derives it from the anchor.
2. The full resumable research anchor (path on the workers, sha256 from its index, configuration sha256).
3. Exact revisions: trainer source list, encoder file, feature schema, evaluator, probe scorer, STIT commit,
   foundation (hub revision and file hashes), frontend / IPA contract.
4. Training provenance: data manifests' hashes, rows per language, steps, seed, parent.
5. Capability matrix (`docs/MODEL_CAPABILITY.md`): per language and per capability VERIFIED / MEASURED-WEAK /
   NOT MEASURED / FAILED, with the evidence file.
6. Regression results against the previous generation and the real-speech floor.
7. Known limitations, written first.
8. Model card and a reproducible inference example (command, expected output hash where generation is deterministic).
9. **Reproducibility Pack:** ship the contract-compliant dataset/sidecar receipt and the run/release receipt defined
   in `docs/reproducibility.md`, with compressed manifests or public-safe hashed references, source/licence records,
   transformations, prompt policy, configuration, genealogy and checksums. The pack must pass its appropriate
   clean-room or historical-exception check; no audio, transcript, prompt or dataset is copied unless redistribution
   is explicitly verified.

## Gates
| step | needs |
|---|---|
| experimental preview | per-language intelligibility at or near the real-speech floor of the evaluator, or the language listed as unsupported; stopping reliability stated per language; speaker similarity and a listening pack with human references and the earlier models (or "not measured" in the card's first lines); runtime figures; a loader that runs outside the training tree; the owner's listening and the owner's explicit approval of the exact files (hashes) |
| stable release | the preview gates met without "not measured"; every claimed capability with recall, twin false alarms, identity and uncertainty; an independent rerun of export and evaluation |
| new generation G(n+1) becomes current | no regression beyond the stated noise on every supported language of G(n) (intelligibility, stopping), every capability claimed for G(n) re-measured, the anchor reproducible; then G(n)'s experimental arms may be retired (storage policy), its anchor and release stay |
Independently trained checkpoints are never merged by averaging. A consolidated generation is trained (jointly, or
sequentially with rehearsal once `docs/NEXT_CYCLE.md` shows retention) and judged by the gates above.

## Publication
Commits and documentation: ordinary. **Weights, cards on the hub, tags: only after the owner approves the exact
artifact.** A prepared candidate lives under `releases/<tag>/` (manifest and card in git; weights on the workers).

## Decided by the owner on 2026-12-12
- Hub repository: `pocket-tts-upb` stays the home of UPB releases. `v0.1.0`, its files, their compatibility and the
  default branch are preserved; `v0.2.0-preview.1` (first UPB-native generation) goes into its own versioned
  directory with its own tag. No weights are uploaded before the owner approves the exact files.
- W2-HYBRID is the immutable G1 research anchor: research continues from DERIVED checkpoints, never by changing it.
- A language present in training is not a validated language: a card lists as supported only what an evaluation
  supports, and names the others as trained-but-not-validated.
- Weight merging of independently trained checkpoints is a diagnostic experiment only (one was approved and is in
  cycle NC1); it is not a consolidation method of this policy.

## Open items of this policy (from the independent review of 2026-12-12; not yet decided)
- A version contract for the IPA → feature mapping (`upbn/schema_v3.py`, the segmenter): fixtures that fail when an
  index or a parse changes, and the schema version in every release manifest.
- The foundation files are hard links into a hub cache: copy them to a read-only directory of their own.
- A GPU resume check for anchors (ledger OWN-14 is open: only CPU resume is shown).
- The legacy models' frontends and inference scripts must stay runnable for matched comparisons, not only the weights.
- A deprecation / takedown procedure for a published file (licence problem, corrupted export, safety).
- Redistribution terms of the seven training sets and a voice-consent statement, before any weights are public.
- W2-HYBRID was designated research anchor by the owner while two of the roadmap's own anchor gates are unmet
  (parent-language retention measured with power; replication on two parents for every claimed capability): the
  designation stands as a research decision, the unmet gates are stated in `docs/MODEL_REGISTRY.md`.
