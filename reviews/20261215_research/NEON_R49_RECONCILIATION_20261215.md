# R49 Neon reconciliation — 2026-12-15

- Reviewer: Neon High, `gemini-4-neon-high`, effort `high`, read-only plan mode.
- Prompt source: `reviews/20261215_research/PROMPT_R49_NEON_20261215.md`.
- Bundle marker: confirmed; 8 files inlined.
- Bundle SHA-256: `01d96c2bf3e443feea51eb034d49dff2404c86b8eb1390eb6ad11f149f36c5b3`.
- Exact answer: `NEON_R49_REVIEW_20261215.md`, SHA-256 `ab83eb51fca0fbeff13c14a14b74d364837b3fbf9b5ce66bba079e156b399ec6`.
- Verdict: **HOLD** for the GPU chain as preregistered.

## Reconciliation

1. **Confirmed and adopted:** E1 did not implement teacher forcing; its seed
   list omitted 47; guided-only EOS and head-averaged attention cannot separate
   the proposed mechanisms. The preregistration is amended before any GPU
   queueing.
2. **Confirmed and adopted:** the existing queue generator uses non-`SA-`
   IDs, lacks full source identity and artifact expectations, has permissive
   dependency defaults, and the runner can mask scorer failures. No generated
   entry is accepted for R49.
3. **Confirmed and adopted:** dgx2 has divergent EOS runner hashes and the
   hard-coded mutable staging path would make a copied script ineffective. The
   stale route remains blocked; a new immutable staging root and full hashes
   are required.
4. **Confirmed and adopted:** E0 needs distinct target-content and acoustic
   speech-end labels; E2 needs tail-trim as well as lead-trim, a locked
   within-speaker/cross-speaker panel and a resolvable paired rule; M needs
   multi-seed paired bounds and explicit invalid-instrument handling; U-0 must
   start with a small codec calibration gate.
5. **Not adopted as evidence:** Neon’s hypotheses about the likely failure
   mechanisms remain hypotheses until the corrected probes run. No threshold,
   checkpoint, MIT label or release is promoted from this review.

Immediate action is CPU-only recovery and targeted historical result retrieval.
GPU work resumes only after the corrected executable chain is independently
reviewed and passes the global and R49 sub-budget guards.
