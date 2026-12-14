# Reproducibility, checkpoint genealogy, provenance

## Dataset Reproducibility Contract — canonical specification

`AGENTS.md` binds agents to this specification; release and outcome documents point here for the details. The
contract applies to every authoritative train/evaluation population and every substantive evolution: a new language
or pool, selection rule, download, preprocessing/G2P or audio transform, IPA/phonetic mapping, stress/tone or
prosodic annotation, prompt policy, or evaluation subset. Level-1 exploratory probes may use the lighter hash and
subset record defined in `docs/EVIDENCE_LEVELS.md`; a confirmatory result, model generation or release needs the
full contract.

### Two hash-linked receipt layers

1. **Dataset/sidecar receipt, before training.** Use STIT `stit.dataset-receipt/1`, or a documented compatible
   extension that `stit.receipt.check` can validate. It describes only the effective data/metadata construction:
   source inputs, transformations, exclusions, output manifests/sidecars and rights. It must not depend on a future
   checkpoint.
2. **Run/release receipt.** `RELEASE.json` and the training/run receipt reference the dataset receipt hash(es),
   then add foundation/initial checkpoint, trainer/encoder/evaluator/STIT revisions, configuration, seed(s),
   optimizer and stopping policy, resulting checkpoint/export hashes, and the evaluation evidence. This avoids a
   circular requirement when one dataset is reused by multiple seeds or models.

### Required dataset/sidecar fields

Every receipt or a resolvable, hashed sidecar must contain:

- exact source URLs or identifiers, provider revisions/download configuration/splits, dataset and metadata hashes,
  and a rights matrix distinguishing training permission, redistribution permission, and speaker voice/prompt
  publication consent;
- exact target and prompt recording IDs/roles, original and normalized transcripts, effective IPA, stress, tone,
  G2P and phonetic-mapping versions, Unicode normalization, and every preprocessing/audio transform (sample rate,
  channels, encoding, silence trimming, VAD settings, duration checks and prompt-split policy);
- the effective manifest, stable row order, seed(s), language/corpus/speaker strata, duplicate policy, exact
  exclusions/substitutions and reasons, plus target/prompt/source integrity checks;
- provenance and schema for boundary, pause, duration, stress and other prosody annotations. `annotated` versus
  `unannotated`, `boundary_known`, and machine-readable `unannotated_reason` are explicit; unknown is never a
  verified no-boundary observation, and recovery never drops or imputes such rows;
- deterministic download, selection, preprocessing, annotation and reconstruction scripts by commit/hash, Python
  and non-Python dependencies (for example `espeak-ng`, `ffmpeg`/`sox`), complete configuration, exact command
  template, output hashes and the builder/toolkit versions;
- exact IPA frontend contract: frontend name, version/revision, implementation hash, table and rewrite hashes,
  tokenizer/normalization settings, and the effective route for every row or an explicit `NO_ROUTE` status. The
  receipt must distinguish table cleanup, diacritic normalization, unmapped-character passthrough and genuine
  backend fallback. No eSpeak, phonemizer, AfricaG2P or other route may be selected implicitly; an unavailable or
  unsafe route fails closed and remains non-authoritative until reviewed;
- component-level licence records for frontend software, rule tables, generated IPA labels, source dataset/audio,
  foundation, codec and model weights. A GPL tool's licence is not silently propagated to ordinary generated labels
  or a trained model, and permissive table/code terms do not grant rights to the source dataset or speaker audio;
- `parent_dataset_receipt_sha256` and `delta_type` (`metadata_recovery`, `population_change`, or
  `transform_change`), with exact added/removed/modified row or sidecar counts/IDs and the invariants tested;
- the linkage fields needed by the run/release receipt, while keeping checkpoint identity in Layer 2.

Receipts and hashed manifests must not contain wall-clock timestamps, hostnames, machine-local absolute paths or
undocumented environment state. Two builds must run in separate output directories and fresh processes and compare
equal for every promised output, receipt and checksum.

### Incremental identities and historical exceptions

Each version names its parent receipt and records its exact delta without duplicating heavy sources. `G1-original`
is the immutable historical dataset and model. `G1-recovered` is metadata/provenance recovery only: it may add a
verified sidecar but cannot change pool membership, audio, IPA, split, order or training semantics. `G1-enhanced`
is a new derived population with its own receipt; filtering or imputing unannotated rows creates a new named view,
never an update to `G1-recovered`.

Post-contract pools must rebuild end-to-end from declared upstream sources in a clean environment. A source that is
externally retrievable but not redistributable is rebuilt by retrieving the declared URL/revision and verifying its
hash, without bundling the source. A grandfathered historical subset that depends on preserved DGX artefacts is
labelled `HISTORICAL_DGX_SOURCE_DEPENDENT`; its immutable-manifest and deterministic-sidecar checks still run, but
it is not claimed to be an upstream clean-room rebuild. No historical subset is silently replaced by a reconstruction.

### Public release gate and G1 link

Before a public release, perform the clean-environment check appropriate to the source class, including receipt
validation, no-absolute-path/no-restricted-text scans and a shipped-command self-test. A Reproducibility Pack may
include full manifests, transcript/IPA metadata or audio only where redistribution is explicitly verified. Otherwise
it publishes public-safe IDs, revisions, hashes, transformations, licence notices and retrieval/verification
instructions; training permission alone does not grant redistribution or voice-cloning consent.

The immutable G1 preview is `gabrione/pocket-tts-upb`, tag `v0.2.0-preview.1`, Hub commit
`846c73a40092692f89363f4965b639d8d3119a52`. Its companion G1 pack must be published under a separate companion
tag/path (for example `v0.2.0-preview.1-repro.1`) and linked from the card; it must never mutate the 41 files of
the existing model tag. The current pack index records the 100%-recovered historical DGX join and must state that
this is not, by itself, proof that every upstream corpus can be reconstructed or redistributed. The
`RELEASE_REGISTRY.md` publication record is authoritative; the embedded `RELEASE.json` in the immutable tag is the
historical staging manifest and is not silently rewritten after publication.

## What is in git and what is not
- In git: code, tests, queue entry generators, every review with its prompt, readout tables and evidence exports.
- Not in git (on the workers only): datasets, audio, weights, run directories, the pinned deployed trees.
  `provenance/LOCAL_ARTIFACTS_20261211.json` lists what stayed outside at the migration, with sha256.
- `.gitignore` excludes weights, audio and archives by extension. Do not add them.

## Checkpoint genealogy (campaign R9 / R10)
```
Pocket TTS English 24-layer base
 └─ parents, 8,000 steps (upbn/train.py):  W2-HYBRID · W2-FLAT · W2-SHUF · atomic · W2T-FLAT (trimmed targets)
     └─ acquisition arms, 1,000 steps from the parent's EMA (upbn/acquire3.py):
        R10-<ARM>-A4K[-S2|-S3]   seen arm (every Kabyle segment trained)
        R10-<ARM>-XZ[-S2|-S3]    zˤ held out        R10-<ARM>-XS   sˤ held out
        replay-only controls of the same seeds; R10-ATOM-XZ-ANALOGY = derived copy with an analogical row
```
Run directories: `$R9/runs/<RUN>/train/checkpoint_<step>.pt` with `config.json` (the trainer's arguments) and a
per-checkpoint index; a peer's checkpoint is copied under `runs/FROM-PEER/` and verified against its index.
Earlier generations (Mixed23, A-series, the November campaigns): `history/` and `../EXPERIMENTS.md`.

## Provenance rules
- Parents and historical evidence are immutable. Provenance archives are never modified, reorganised or deleted.
- A derived checkpoint (EOS head, segment map, analogical row) is a NEW directory with a `derivation.json` proving
  every other tensor equal and the source's sha256 before and after.
- Every readout records the hashes of its sources; the evaluator's contract is authoritative for what was imported.
- Historical records keep their original paths (`research/upb/...`, worker paths). They are not rewritten.

## Publication (2026-12-11)
The repository is public (https://github.com/mynah-org/upb) with its history. Before the first push the whole
history was checked for credentials (none), client material (none found), and files that do not belong on a public
host. Removed from the PUBLISHED history only: generated audio (`*.wav`), small checkpoints (`*.safetensors`),
source-snapshot archives (`*.tar.gz`) and one tool log listing directories of a development machine. Everything
else is as written, including failed and withdrawn results, machine paths in scripts and logs, and the reviews.
- `provenance/HISTORY_EXCLUSIONS_20261211.json`: every removed path with its size and git blob id.
- `provenance/COMMIT_MAP_20261211.tsv`: original commit id → published id. **Records written before the migration
  (ledger, reviews, state logs) cite ORIGINAL ids**, usually abbreviated to 7 characters; look them up in the map
  (`grep ^4a88d03 docs/provenance/COMMIT_MAP_20261211.tsv`), which also gives date and subject.
- The unfiltered history is kept locally by the owner (a git bundle and the former nested checkout).
- `provenance/LOCAL_ARTIFACTS_20261211.json`: files that were never tracked and stay local.
Licences: `../LICENSE`, `../THIRD_PARTY.md`.
