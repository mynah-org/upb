# Helium + Neon DP/protocol reviews — coordinator reconciliation

Date: 2026-12-29. Inputs: `helium/HELIUM_ANSWER.txt` (23,778 bytes),
`neon/NEON_ANSWER.txt` (22,888 bytes, verdict **REJECT** as drafted).
Both reviewed the actual `g50_dp.py` v1 + protocol + controller Tier-2
integration. Every blocking item was verified against source by the
coordinator and fixed; the DP was rewritten (v2) and re-verified by
192-test suite run (incl. exact brute-force enumeration).

## DP defects found and fixed (all reviewer-confirmed, coordinator-verified)

1. **Transition graph wrong on odd j.** v1 charged `kappa_skip` on every
   j-2 transition: penalizing legal direct phone→phone CV transitions
   by −3.9 nats and letting identical adjacent phones merge. Fixed:
   skip arcs only into even (blank) states at `kappa_skip`; odd direct
   transitions legal only for distinct adjacent phones at
   `kappa_step`, forbidden for identical (geminate invariant restored —
   new test: one long phone cannot complete target [1,1]).
2. **Forward/Viterbi measure mismatch** (coordinator's brute force
   caught it first; both reviewers confirmed): Forward omitted
   `kappa_step`. Fixed — single path measure; enumeration test asserts
   Viterbi max AND Forward end-logsumexp to <1e-9.
3. **Latch dilution.** Utterance-mean LLR floor clears a single omission
   after 0.54 s of clean speech (Helium's exact counterexample,
   coordinator-reproduced). Replaced with backtrace conditions:
   non-OOV skip count == 0 (zero dilution at any length — new
   late-omission regression test), OOV occupancy ≥1 subframe/phone,
   per-word LLR floor when boundaries known, window+mean floors as
   secondary. Latch also requires best path exited into final blank.
4. **OOV wildcard fail-open.** Per-frame `kappa_oov=1.0` made long real
   OOV phones cheaper to skip than emit (≥80 ms). Fixed: one-time entry
   penalty; OOV spans excluded from LLR accumulation only along the
   winning path; skipped OOV slots fail occupancy and cannot certify.
   Label semantics documented: PARTIAL certifies occupancy, never
   OOV identity. Target phone bounds validated at init.
5. **Shadow R1 broken.** No back-edge existed (`_word_starts` dead) and
   missing `kappa_step` false-fired repetition on clean speech after
   ~26 phones (Helium's arithmetic verified). Rebuilt: word_end→
   word_start one-way entries (ban onto OOV starts), internal parity,
   full-restart fallback without boundaries. Tests: unscripted mid
   repeat fires, clean 42-phone utterance never flags, scripted
   reduplication completes clean.
6. **Numerics/perf.** `-inf` sentinel (was −1e18), fail-closed emission
   validation (finite, ≤0, normalized), O(P) unconstrained track,
   bounded LLR history.

## Controller Tier-2 defects found and fixed

- Tier-1 babble guard + recovery ran before Tier-2 and could abort
  healthy authoritative utterances → authority pre-ingested before
  both; Tier-2 authoritative gates Tier-1 babble/recovery from frame 0.
- Failover (high OOV) suppressed only Tier-2 success while Tier-2
  failures still aborted → all Tier-2 failure triggers now gated by
  `not failover`.
- Post-latch babble/silence used RMS hysteresis (quiet-babble blind
  spot) → decoupled Tier-2 VAD counters via `ver_vad_active` signal
  with RMS fallback; latched-but-LLR-bad tails bounded by explicit
  tail timeout (`FAILED_OMISSION`, never hang-to-bound).
- `ver_oov_frac` outside [0,1] → `FAILED_NUMERICAL`; non-bool
  `ver_repeat` fails closed; `_ver_completed_latest` cleared on
  missing signals and gated by failover in `_state()`.
- `aggregate_frame` helper pins the 50→12.5 Hz interface: latch/LLR
  from last subframe, repeat OR-ed (transient alarms not subsampled
  away), VAD any-active.

## Protocol amendments accepted (MR2_PROTOCOL.md v0.1 updated)

Continuous-DP mandatory (prefix-filter argument confirmed by Helium);
known-before-frame-0 OOV bypass; post-latch DP-track freeze option;
training-contract risks closed (drift false-alarm gate per promotion,
recalibration+hash-pinning on verifier retrain, IPA frontend parity
pin, negative VAD regimes, detached re-probing preferred over
anchoring, worst-language floors, Track-C diagnostic-only Tier-2);
permanent-resolution contract gains clean-ref false-failure ceilings
and adjudicated-completeness coverage floor.

## NOT verified (LAN Stage 3 items)

Trained emission net behavior on real audio; kappa_skip/kappa_oov/
kappa_rep calibration values (defaults are placeholders); Mimi
intrinsic buffering lag (impulse test owed — the 12f→13f shift may be
wrapper chunking, not codec); DP CPU latency at 50 Hz in serving
Python; per-word LLR behavior on real alignments. Default public
inference path unchanged; preset M2 is opt-in only.
