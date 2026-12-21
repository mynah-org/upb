# Neon #19 reconciliation (2026-12-21T03:40Z)

Answer: `ANSWER_raw.txt` (22.4 KB, both questions answered).

## Q1 EOS — adopted: E5+E1+E2 (CPU) → E3 2×2 → E4 hold

Executed same-night: E5 source read (eval is single-shot, no
chunking — F2 chunk-spike ruled out by construction), E1 duration
terciles (elevation concentrated in longest tercile), E2 trajectory
(no spike signature), E3 head-swap (heads cos≈1.0, swap = zero
change; locus = backbone state trajectory). Receipt:
`reviews/20261221_eosmech/EOS_MECH_RECEIPT.md`. E4
(duration-matched replay prevention) released for DESIGN only;
GPU arm needs owner prioritisation (EOS track vs promotion design).

## Q2 Track C wiring — REVISE adopted before implementation

- Gate 0 (chunking/KV audit): ANSWERED from pinned evaluator
  source — single prefill, no chunking in eval path. Serving-time
  chunking divergence recorded as deployment caveat.
- KV-cache partial-depth bypass confound adopted into design:
  final-layer A1 effects must pass a reach check (donor delta must
  reach final-layer states actually read at AR steps); layer
  profiles interpreted only above the bypass floor.
- Chunk-boundary recording (Option 2) moot for eval (single
  forward) but prefill assertions (one prefill forward per item,
  seq_len == offset+len(tokens)) adopted fail-closed.
- Added falsifiers adopted: pre-insertion prefix zero-delta,
  final-layer/KV reach check, +2 RoPE-shift neutral placebo,
  RNG-lock + twin-FA/EOS rollout integrity.
- Stage ordering adopted: pure tests → independent review →
  worker smoke (incl. α=0 bit-equality) → batch.

## Status

No GPU entry stems from this consult. Track C implementation
remains design-complete, code-pending (needs review+smoke cycle).
EOS E4 design is the next GPU decision point (owner).
