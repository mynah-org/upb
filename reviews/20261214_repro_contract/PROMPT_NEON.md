# Neon High review prompt — permanent Dataset Reproducibility Contract

Read-only review. Do not modify files, run training, upload, access credentials or alter worker state.

Read the actual current `AGENTS.md`, `PLAN.md`, `docs/RELEASE_POLICY.md`, `docs/RELEASE_PROCESS.md`,
`docs/DATA_OUTCOMES.md`, `docs/reproducibility.md`, and
`releases/v0.2.0-preview.1/REPRODUCIBILITY_PACK.md`.

Assess whether the documentation now defines a non-redundant, enforceable permanent Dataset Reproducibility
Contract for every substantive model/data evolution: exact source/revision/split/licence records, target/prompt
IDs, original/normalized/IPA text, G2P/preprocessing/mapping versions, manifest order/seeds/exclusions/duplicates,
prosodic annotation state, deterministic scripts/dependencies, parent receipt and checkpoint/trainer/evaluator
genealogy, incremental deltas, clean-room reconstruction, and the distinction between training permission and
redistribution permission.

Check specifically that `G1-original`, `G1-recovered` and `G1-enhanced` remain separate, that provenance recovery
cannot silently change the training population, that unrebuildable historical subsets are preserved, and that G1's
100%-recovered pack can be linked to the immutable HF research preview without implying that audio/text may be
redistributed. Identify omissions, contradictions or redundant structure. Return PASS / PASS WITH CHANGES / NO-GO,
with only concrete changes needed before committing. Do not treat the documentation as permission for training or
upload.
