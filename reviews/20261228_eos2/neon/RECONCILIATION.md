# Neon reconciliation — EOS/temporal round 2 (2026-12-28)

Bundle: NEON_BUNDLE.md (17 file blocks, 142,668 bytes, marker confirmed).
Answer: NEON_ANSWER.md. Every load-bearing factual claim in the answer was
re-verified by the coordinator in source before adoption (citations below).
Material findings Neon raised that the coordinator ACCEPTS as design
corrections (all verified):

1. **No terminal sentinel exists in serving** (Q1). `cursor.py:49,84` defines
   `mass_terminal = attn[:, -1]`; in the real layout ([ATTENTION_AUDIT](../attention/ATTENTION_AUDIT.md) §2) the training EOS slot is on the acoustic-output side
   (`prefix + n_real`), serving has no EOS token, and `attn[:, -1]` at decode
   is the previous generated frame, not text end.
2. **No sparse cursor head** (Q1): head-averaged prefix mass is a measured
   null; scan384 top-16 = 16.5%; ABL-TERM falsified for head steering. A real
   diagnostic must use per-head `[T, 24, 16, n_seg]` summaries, row 0 only
   under CFG, text-renormalised COM reported with raw sink-inclusive mass
   and `w·||v||` weighting, pinned to an explicit `[n_b, n_v, n_seg]` layout
   (term10/kv0 off-by-one hazard).
3. **Decodability split leakage** (Q1): `cursor.py:228` `_ridge_r2` uses an
   interleaved even/odd frame split inside one utterance — temporal
   interpolation, not decodability. LAN gates require utterance- and
   speaker-disjoint splits and realised content from decoded audio
   (alignment/phone recognition/human audit), not hidden-state decoding.
4. **Instrumentation overhead is not zero when installed** (Q1): disarmed
   proxy still dispatches 24 wrappers/frame; armed `.detach().cpu()` syncs
   per SDPA call. Required gate: uninstalled-vs-disarmed and
   armed-vs-uninstalled bit-exact `z`/EOS-logit/stop-frame identity
   (N≥20, fixed seeds) plus the `max |(recomputed_w @ v) − real_sdpa_out|
   < 1e-3` fidelity check across all 24 layers. This closes D4's unresolved
   97/100 capture-vs-nocapture non-identity before any capture is trusted.
5. **Wrong target slice** (Q1/Q2): premature-EOS headroom is zero
   (0/18 PT, 0/30 AR). Target slices are excess terminal silence (19.8%),
   `hit_max`/`caps8` (2.26%), babble/repetition, suspected omission.
6. **Supervision confound in the factorisation prototype** (Q2):
   `JointModel` is supervised only on END (`factorised_heads.py` `losses()`,
   joint branch) while independent/conditional receive dense C/A labels.
   The synthetic holdout result therefore compares supervision density +
   factorisation vs END-only, not factorisation alone. LAN requires a
   label-matched joint-aux/hard-negative control. Additionally the
   conditional `BCE(p_end, END)` term leaks C=0 gradients into the A|C head
   (proportional to pC); LAN form must use log-space product without that
   term on C=0 frames.
7. **Causal A label required** (Q2): A must be consecutive locally-silent
   frames since the most recent local speech frame. Defining A from the
   whole-file offline `speech_bounds` final speech end leaks C into A and
   collapses the factorisation (verified reading of
   `factorised_heads.py` docstring sketch vs FORENSICS2 §1).
8. **Single-checkpoint ablation non-identifiable** (Q3): decision-level
   switches on one trained checkpoint cannot separate P0-train from
   P0-diag or P1 serving gain. Replaced by the staged matrix below.
   `cursor_only` as prototyped requires an internal realised-content
   module that does not exist at serving — not an independent arm.
9. **Gate v2 operating point** (Q4): `v2_energy1` (no completion signal)
   recovers 46.14 s legit = v2_ideal, vs v2_proxy 19.58 s (FORENSICS2 §3,
   coordinator-verified). `proxy85` is reference-span-based and does not
   exist at serving. Serving use is DROPPED as specified pending: human
   listening/ASR audit of `4336` (babble hypothesis unresolved), a servable
   causal completion signal or pure-energy rule, tier-2 absolute dead-air
   ceiling (5–6 s) against stuck completion<0.5, and an external panel
   with first-long-pause utterances. The gate remains a diagnostic
   comparator only; backbone gates always score un-gated raw EOS.
10. **C-1 non-identifiability** (Q5): in TEMPORAL_DESIGN §3.2 the M1 and M2
    columns are identical on every cell (coordinator-verified). The
    preregistered decision rule is invalid until an early-step
    hidden-state probe (steps 0–5: C0 vs C1/C2 vs C3) + `cfg=1` check are
    added. T-1 stays as a diagnostic; the T-2 shared trunk is DEFERRED
    (remove trailing-acoustic side-input shortcut; words[] QA C-3 still
    blocks); standalone P2 is subsumed — the Stop-Gradient Twin becomes a
    control arm inside whichever shaping arm advances, not its own screen.

## Adopted LAN order (supersedes PLAN §13.41 P0/P1/P2 wording)

| Rank | Experiment | Est. GPU-h | Gate |
|---|---|---|---|
| S0 | Revised P0 Stage-0: SDPA fidelity + bit-exact parity + per-head row-0 prefix-attention diagnostic on frozen D3A3000, realised content from audio | 0.1–0.2 | Null cursor ⇒ cursor gating dropped permanently |
| M0/M1 | On-manifold flow-feedback training vs ordinary continuation control, 2 seeds, matched | ~2.0 | Primary: TF→free shift (0.639) narrowing + late-tail/caps8 change; retention guard |
| T-1 | Revised C-1 battery (+ early-step probe, cfg=1 check, prompt-speaker identity) | 0.5–1.0 | Identifiability fixed before run; unresolved speaker ID ⇒ INCONCLUSIVE cells |
| M2 | Factorised C×A\|C (causal A, log-space, no C=0 leak) with M2-drop vs M2-fact readouts; label-matched joint control conditional on signal | 1.5–3.0 | Dual: compositional-holdout pause safety + free-run (C=1,A=1) late-tail efficacy |
| KA-VEL2 | Measurement-only velar panel (≥150 paired primary tokens, ≥100 clusters), after enriched census on VE1/VE2 supply | 0 training | Census first; 120-sentence unenriched target refuted (ACQUISITION_PREP2 §2.2) |
| M3 | Combined P0-train + P1 — only if M1 and M2 each show distinct gains | conditional | Interaction test, not a default |
| T-2 / P2 standalone | Shared-trunk temporal aux / twin screen | deferred | Blocked on C-3 words[] QA + shortcut removal |

EOS acceptance battery requirement (all arms, registered before LAN):
multiple languages, ≥2 generation seeds (≥5 for T-1 cells), internal
pauses incl. first-pause >0.8 s, quiet terminal consonants/unvoiced
endings, short/long utterances, omission/repetition/wrong-suffix controls,
frame caps, excess terminal silence; robustness re-checked after the next
phonetic acquisition, not only on the parent checkpoint.

## What did NOT change

Frozen-state monitors remain closed (S74-05/08). Recurrent in-loop state
and NeuTTS-style interleaved FSM remain rejected-for-now. Coupled
boundary-into-acoustics remains deferred until an uncoupled arm succeeds.
The CPU prototypes stay SYNTHETIC diagnostics (proto/README errata): their
sentinel/split/supervision definitions are superseded by items 1–7 above
for any LAN use; the conflation-killer tests (cursor≠content) remain valid
as logic tests. Neon verdicts are scientific input, not gates; no gate was
weakened, no claim promoted.
