# Neon preserve-score R3 reconciliation

Date: 2026-12-15

Neon High (gemini-4-neon-high, effort high) reviewed the actual experiments/nc1/preserve_score.sh and experiments/nc1/run.sh from the sanitized inline bundle.

Verdict: PASS for static implementation review.

Confirmed by the review:

- scorer and preparation failures propagate non-zero to the queue;
- generation and scorer outputs are staged in a fresh directory and committed atomically;
- partial or unmarked recognition outputs are preserved and cannot be reused;
- source/output hashes, condition, CTC snapshot and scorer threshold are checked on reuse;
- duplicate names, invalid names, empty generation paths and concurrent writes fail closed;
- the documented CLI forms and run.sh output paths remain compatible.

Remaining unverified runtime boundaries:

- worker execution of the revised script and actual queue handoff;
- fetch.sh error semantics under the redirected lock descriptor;
- full compatibility with historical NAME=DIR references and the live scorer on every panel.

Decision: deploy only after bash -n, worker SHA equality and a CPU score smoke. Treat the first smoke as operational validation, not scientific evidence.
