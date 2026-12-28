# Neon reconciliation — continuation round 3 (2026-12-28)

Bundle: `NEON_BUNDLE.md` (11 file blocks, 112,880 bytes, marker confirmed,
file count confirmed in line 1). Answer: `NEON_ANSWER.md` (27,323 bytes).
Verdicts: **REVISE ×4** (Q1 eosfix, Q2 Arabic A/B/C/D, Q3 fixed-Tv, Q4 LAN
order). Every material claim was re-verified by the coordinator in source
before adoption; fixes below were applied and re-tested this window
(`python3 -m pytest -q reviews/20261228_cont/eosfix/` → **30 passed**;
was 24 before the round-3 fixes). GPU/torch behaviour remains NOT verified.

## Q1 (eosfix) — accepted, fixed in code

1. **`deterministic_group_split` birthday collapse** — verified
   (`splits.py` nominated utterances, then expanded by speaker). Fixed:
   speaker-first shuffle + greedy bin-pack to the utterance target,
   fail-closed if all speakers would be consumed. Regression test:
   20 speakers × 10 utterances at 0.2 (old code: ~87–100% of speakers
   pulled in; new: 1–8 speakers, fraction in [0.15, 0.30]).
2. **`joint_aux_loss` masking mismatch** — verified (`factorised_loss.py`:
   A-aux over all frames vs factorised A|C over C==1 frames). Fixed:
   `a_aux_mask="c1"` is now the default (masked, matching
   `factorised_loss`), `"all"` retained as the explicit unconditional
   variant; `JointAuxLoss.n_a_frames` records the averaged set. The
   residual total-gradient-norm difference (extra `w_end` END term) is
   documented in the module: matched w_c/w_a separates supervision
   density, not gradient scale. M2-drop/M2-fact readout semantics remain
   a LAN-spec item (§13.43 M2 gates), not a code property.
3. **Missing value-weighted region masses; silent 3D pass-through** —
   verified (`cursor_contract.py` had `w·||v||` COMs only; 3D input
   returned unchecked). Fixed: `vw_text/bos/voice/history_mass` region
   shares on `StepSummary`/`FramesSummary` (NaN without value norms);
   3D `[L,H,KV]` input now requires `assume_row0=True`.
4. **Causal-A traps** — verified (`causal_labels.py` docstring admitted
   leading silence counts; A fired on leading silence; strict sequential
   C crediting stalls forever on one dropped phoneme). Fixed: A requires
   a prior speech frame (`_seen_speech` gate in both builders);
   `c_label_from_segments(allow_skips=False)` raises at end-of-scan when
   crediting stalled behind evidenced units (deletion fail-closed),
   `allow_skips=True` is the explicit deletion-tolerant mode. Threshold
   causality is now a stated contract (fixed corpus constant or causal
   prefix calibration; whole-file statistics forbidden) — enforcement is
   by caller discipline + review, recorded NOT-verified for LAN scripts.
   The 1-frame lookahead in crediting on `end-1` is inherent to segment
   completion and stands as a documented hazard.
5. **Missing `text_id` disjointness** — accepted with scope: optional
   `text_id` on `UtteranceGroup`, checked in `assert_disjoint` when
   recorded (empty = unknown, unchecked; parallel-corpus LAN panels must
   record it). The dead frame-overlap branch is retained (exact-id case);
   renamed-utterance frame aliasing remains a documented limitation.
6. **Negative-control scope** — accepted: unit controls are decisive for
   the Round-2 logic bugs only. S0 additionally requires an audio-aligned
   elapsed-time baseline on real captures (PLAN §13.43 Stage 0).

## Q2 (Arabic) — accepted; spec errata appended to ARABIC_DIAG.md

Underpowering (6 texts/4 emphatic tokens/1 seed) ⇒ LAN panel ≥30 texts ×
≥3 seeds. The "interval covering 0 ⇒ falsified" rule is replaced by a
pre-registered δ_min futility bound (upper CI < δ_min falsifies; otherwise
INCONCLUSIVE). Arms B/C are gated on worker §d.1/§d.3 (D3b IPA inventory +
SegmenterConfig): arm C dropped if stress marks are untrained/stripped.
2×2 (segmental × timing) decision matrix, competing-hypothesis alignment
(duration-only MFA is insufficient for identity), calibrated Arabic ASR
complement, and the Arm-D disjointness/EOS-retention guard are recorded in
the errata. Neon also confirms serving conditions on Mimi voice latents,
not `prompt_ipa` (source-side), so stale `prompt_ipa` is a metadata defect
with acoustic effect INCONCLUSIVE until the §d.2 worker-bundle check.

## Q3 (expressive/fixed-Tv) — accepted; errata appended to EXPRESSIVE2.md

Neon did not receive §§(a)–(b) (bundle truncation, its line 6): the IT
numbers remain coordinator-computed only. Adopted: signed per-text paired
seed-mean statistics (both directional shift and variance/decorrelation)
replacing the unsigned envelope rule; ≥12–16 texts; silence-trimmed
prompt + timbre-similarity controls for the silence-relocation confound;
2-half-swap seam control; interpretation bound (order sensitivity ≠ rate
transfer). H-shared vs corpus-rate/trim prior vs universal punctuation
stripping vs prompt rate stay open pending the §(c) cells.

## Q4 (LAN order) — adopted with revisions (PLAN §13.43)

Permanent EOS battery + parent baseline move BEFORE M0/M1; all 0-GPU-h CPU
audits (Arabic §d, KA-VEL2 census, Amharic census) move to a Day-1 parallel
CPU track; fixed-Tv merges with/ahead of T-1 and shares ID cells; parents
pinned per stage (EOS line: D3A3000; Arabic/expressive: D3b@3000-R1
`SEQSTEP5D3BAR-S23R1` — findings do not transfer across parents without
re-measurement); GPU-h revised upward (M0/M1 pilot-priced, S0 sync risk,
powered Arabic/fixed-Tv panels). M2 and Arabic C/D stay conditional gates.

## Bundle gaps (Neon-noted, accepted)

`test_causal_labels.py`/`test_splits.py`, `analyze_arabic.py`/
`arabic_rows.json`, EXPRESSIVE2 §§(a)–(b), and ACQ2 §§1–4 were truncated or
absent in the bundle; claims resting only on them are UNVERIFIED-by-Neon
here. Next bundle must include them or scope questions to what is inline.
