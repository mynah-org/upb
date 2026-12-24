# Reconciliation — Neon consultations 2026-12-24 (STIT scorer + progress)

Sources: `neon_stit/ANSWER_RAW.txt` (REDIRECT verdict),
`neon_prog/ANSWER_RAW.txt` (PROCEED-WITH-PROBE-FIRST / HOLD-TRAINING).
Both marker-confirmed, read-only, effort high. Neon input is not a gate,
test, or authorization.

## STIT scorer (branch exp/ctc-completeness @ 18cb172)

Adopted: build on exact pin primitives (`deletion_scores`,
`wildcard_scores`, forward-backward) instead of occupancy; three-leg
conjunctive verdict with terminal / internal-omission / extra-speech
legs kept separate; penalized free-tail LLR for appended content;
abstention only for instrument inability; DEV/CAL/LOCK discipline with
one-time lv60 logp cache before any threshold calibration; second
language replication before leaving EXPERIMENTAL.
Corrections to our v1 prototype accepted (see stit2/CORRECTION.md):
occupancy floor/blank-absorption flaws, terminal-mass inversion under
trailing silence, tautological prefix_posterior_last test, unrealistic
generator. Two genuine bugs were caught by our own new tests during
implementation and fixed with verification: free-tail decomposition
double-counting (fixed via first-entry mass + Bk identity check).
Implemented: module + 18 tests + design doc + capabilities entries;
full STIT suite 573 passed/1 skipped on the branch. UPB pin unchanged
(8b9631f); branch awaits review/merge decision and real-audio screen.

## Progress mechanism (B+D preregistration draft)

Adopted: probe screen before any training (HOLD-TRAINING); Clock and
VAD-Clock baselines mandatory; falsifiers F1-F4 (rate-stretch, pause
drift, suffix-swap/mismatch AUC, truncation false-complete) as
kill criteria; syllabic granularity primary, phone-fractional and
lexical secondary; probe on frozen backbone is diagnostic only
(declared progress is untrusted by construction); M2 layer-band
patching (residual stream, U_P vs orthogonal control) gated on M1;
M3 target-blind soft-DP only after broad-class emission AUC gate;
NeuTTS-style declared events only behind an independent verifier;
training variants (aux progress loss / event interleaving / split
representations) held until M1-M4 evidence. Draft:
`BD_PREREG.md` + `d4_null.py` (split-half/permutation nulls, synthetic
tests green). Duplex audit adds: z-progress beats clock only under
rate variance (protocol must include rate variance), monotone heads
remain falsified (no re-proposal), TRUNC1 blindness confirmed in an
independent codebase — consistent with ES V4.
