# Neon High review — permanent Dataset Reproducibility Contract

Date: 2026-12-14. Read-only review of the actual documentation. No files, workers, training jobs or Hub artefacts
were modified by Neon.

## Initial verdict

**PASS WITH CHANGES.** Neon agreed with the core invariants: `G1-original`, `G1-recovered` and `G1-enhanced` are
separate; recovery cannot silently edit population/audio/IPA/split/order; unannotated prosody is not a negative;
historical unrebuildable subsets must be preserved; and training permission is distinct from redistribution and
voice/prompt consent.

The requested changes were:

1. Make `docs/reproducibility.md` the single detailed specification and reduce other documents to pointers plus
   document-specific gates.
2. Split the dataset/sidecar receipt from the run/release receipt to avoid a checkpoint/data circular dependency;
   require parent receipt and typed delta semantics.
3. Distinguish post-contract clean-room rebuilds, externally retrievable non-redistributable sources and
   `HISTORICAL_DGX_SOURCE_DEPENDENT` historical subsets.
4. Cover audio/prompt preprocessing, non-Python dependencies, rights as three separate permissions, clean-room
   scans and Level-1 exploratory evidence.
5. Link G1's pack to the already immutable Hub tag through a separate companion tag/path and bind it to the exact
   Hub commit, export, anchor and foundation identities.
6. State that the 100% G1 result is recovery of the preserved historical DGX manifest, not proof of upstream
   clean-room rebuildability.

## Reconciliation

The canonical specification now lives in `docs/reproducibility.md`. `AGENTS.md`, `PLAN.md`, `docs/RELEASE_POLICY.md`,
`docs/RELEASE_PROCESS.md` and `docs/DATA_OUTCOMES.md` bind to it without restating the full schema. The G1 pack
now records the immutable model link, companion-tag rule, sidecar/STIT layer distinction, builder and genealogy
hashes, dev identity, historical-source label and the three-way rights limitation.

No training or upload was authorised or performed by this review.

## Final verification

After the changes above, Neon re-read the actual working-tree documents and returned **PASS**. It confirmed that
`docs/reproducibility.md` is the single detailed specification; the other documents are pointers or operational
gates; the two receipt layers, typed delta rules, historical-DGX exception, three-way rights distinction,
audio/prompt/system dependency fields, Level-1 lighter record, path/timestamp hygiene and separate immutable G1
companion-tag rule are all explicit. The G1 pack now distinguishes complete historical-manifest recovery from
upstream clean-room rebuildability.

The final review remains documentation-only and is not authorization for training or Hub upload.
