# Neon T1-design reconciliation — 2026-12-15

Reviewer: Neon High (`gemini-4-neon-high`, effort high, read-only plan mode).
Prompt+bundle (6 files, 31,988 bytes): `PROMPT_NEON_T1_DESIGN_20261215.md`.
Answer: `NEON_T1_DESIGN_20261215.md`. Marker + file count confirmed; rc=0.

## Classification of findings

| finding | class | action |
|---|---|---|
| Gate-0 before any training (~4–5 GPU-h inference-only: RAW French arms, parent retention panel, STIT CPU forensics, train/eval overlap preflight, cfg=1 probe) | CONFIRMED / ADOPTED | Gate-0 queued at takeover: FX3/FX3b RAW 500/2k/4k FR gen+score and parent-panel (panel_test8) W2/FX3-500/2k/4k/K0L/FX3b-500 EMA gen+score on both workers (2.7 GPU-h by entry estimates). cfg=1 and task-vector merge deferred as optional Gate-0b, not silently dropped. |
| B1-REPLAY-TITRATION as the single primary training block (CTRL historical recipe vs BAL 50/50, 2 seeds, to 4k, checkpoints 100/250/500/1k/2k/4k RAW+EMA, comparisons at equal total steps AND equal French-exposure steps, Rule-2 French contrasts, per-language retention bounds, EOS gates; adaptation rule to cosine-LR variant only if Gate-0 triggers it) | CONFIRMED / ADOPTED as the design basis | Preregister B1 after Gate-0 readout, inside the ≤30 GPU-h sub-ceiling; label NON-PROMOTABLE until FR/KAB upstream dataset receipts close (see below). |
| B2 conditional (SEQ-FR-KAB if B1 finds a stable non-forgetting point; else SCHEDULE-EOS-FIX), ≤30 GPU-h, jointly ≤65 with Gate-0 | CONFIRMED / ADOPTED | Recorded as the only conditional branch; trigger evaluated on B1 gates exactly as written. |
| Mechanism ranking: 4k degradation = bulk overexposure drift + EOS/tail insertion spike; PER<floor = hyper-canonical/CFG sharpening + in-hull phonetic overlap; both hypotheses | ADOPTED as hypotheses (not conclusions) | Gate-0 CPU forensics (core-vs-tail edits, speaking rate, per-phoneme confusion, overlap preflight) discriminates before training. |
| Original ideas: zero-weight language profiles for in-hull languages, ≥3-host modifier coverage rule, contrast-dense micro-pools, 2×2 vowel-cell squares + dose sweeps, task-vector merge/patching, decoupled CFG for EOS head | ADOPTED as research programme (each needs its own gate/measurement) | Sequenced after Gate-0/B1 per Neon Q3; vowel-cell and weight-delta analyses are CPU/zero-training and can run in parallel. |
| Kabyle count note (292 vs 146) | RESOLVED (receipt wording) | 146 utterances per arm; 292 = both 2k arms combined in the R0R5 readout phrasing; scored q/k denominators are 33/41 **per arm** in parent and continuations (verified in probe cells). No paired-CI impact. |
| Stop list (no untitrated 4k defaults, no raw-PER-only claims, no training before retention/RAW closure, no promotion on receipt-incomplete pools, no mutable staging, no new QC scripts where STIT exists) | CONFIRMED / ADOPTED | Reflected in `AGENTS.md` dataset/audio rules and in the queue/evidence practice from takeover onward. |

## What remains unverified after this review

Neon read reports and receipts, not the underlying pairing/scoring/probe
implementations or raw binaries. Gate-0 must still close: parent-language
retention under the current contract, codec round-trip cells, RAW
continuations, French contrast cells (y|i, nasal|oral), speaking-rate
confound, and train/eval overlap. Upstream FR/KAB dataset receipts remain
incomplete (documented gaps: no upstream corpus name/revision/licence in
scoped receipts) — B1 checkpoints from those pools are mechanism-only
until receipts close on CPU.

## Decision recorded

Verdict to implement: **Gate-0 now → B1-REPLAY-TITRATION preregistration →
B2 only on trigger**, all inside the 380 GPU-h envelope (Gate-0+B1+B2 ≤65
GPU-h by Neon estimates; entry-estimate accounting prevails in the guard).
No checkpoint promotion from PROVISIONAL readouts. Next Neon consultation:
Gate-0 readout interpretation + B1 preregistration review (one bundle).
