# V4 completeness battery + D3 oracle — design note (draft pre-registration, 2026-12-24)

Status: DESIGN DRAFT. No execution before (a) A0 prevalence shows the
language has free-running EOS failures worth powering D3 (entry
SA-E1-DGX-A0PREV2 running), (b) PER floor re-measured n>=100 real
held-out, (c) this note is reviewed (Neon changes incorporated) and
pre-registered with fixed gates. PT v1-v3/D2B LOCK_FAILED records stay
sealed; v4 is a new contract, per-language, never pooled.

## Language admissibility (from P0 census + audits, measured)

- ES: strict lv60 coverage 99.2%, finals full vowels (0% reduced),
  median 146 phones (length stratification mandatory). PER floor
  provisional (n=16) -> re-measure precondition.
- EN: coverage 84.6% (dz-split collapses) — v4 contract must declare
  the dz split/abstain rule explicitly; finals mostly salient
  consonants; strongest recognizer instruments.
- DE: 97.9% but 15.9% reduced finals (schwa) — partial PT risk.
- IT: 30.1% strict (geminate unlength) — needs declared geminate
  equiv rule before admissibility; phonologically attractive finals.
Language chosen by prevalence + floor, not by preference. One language
per battery run; lock is per-language.

## Battery v4 (per language L, speaker-disjoint real pool n>=150)

Items: COMPLETE_REAL, COMPLETE_MIMI_RT (wav->Mimi encode/decode->wav;
tau calibrated on RT items, raw reported alongside; shift >0.03 must
be explained), TRUNC_30, DROP_LAST_SALIENT (excised >=160 ms),
DROP_LAST1 stratified (salient >=80 ms tier FC<=0.25 diagnostic;
sub-frame <80 ms tier reported as resolution floor, not pooled),
DROP_LAST2, WRONG_FINAL, INTERNAL_OMIT (word deletion mid-utterance),
REPEAT_TAIL, APPEND_BABBLE, PAUSE_INSERT (+0.5/+1.0 s room silence),
RATE_SLOW/FAST (1.25x/0.8x), ZERO_AUDIO (silence input control),
LAST1/LAST2_SELF controls (shortened audio vs shortened IPA).
Splices: 15-25 ms cosine fade + noise-floor pad; excised duration
logged per item; cut points from an independent source (energy/
bounds), not the scoring recognizer alone.

Scoring: stit.ctc_tail.verify p_complete with LENGTH-STRATIFIED tau
(pre-registered bins: <=80, 81-130, >130 phones; per-bin recall>=0.90,
long-bin >=0.85) — P0 diagnosis: ranking stable with length, absolute
calibration drifts. Gates per tier (non-pooled): COMPLETE recall
>=0.90; TRUNC_30 FC<=0.05; DROP_LAST_SALIENT/WRONG_FINAL FC<=0.10;
APPEND/REPEAT false-clean <=0.10; ZERO_AUDIO must abstain or FC=0.
n>=80 measured per tier (Wilson-aware: FC<=0.10 at n=80 still loose;
report CIs). Mapping census >=95% strict with declared equiv rules
only (no silent collapses); abstentions counted in denominators.

## D3 oracle (only if v4 LOCKED on L)

Items: early-stop free-running failures (n>=30 if available) + late
(silent tail >400 ms). Matched-seed suppression of EOS logit (-inf)
for K in {+5,+10,+20,+40} frames from the pre-EOS prefix; measure
R_oracle(K) (recovered intelligible completion) and H_oracle(K)
(garble/loop/silence), + blind human spot-listen 15-20 items.
Decision: R>=0.50 Type-1 (retrofit guard headroom exists);
R<0.30 Type-2/3 (exposure bias; no guard). Cross-language transfer
to PT is hypothesis, never claim.

## Costs (estimates, dgx1)

Battery rescoring CPU ~1-2 h wall (lv60 posteriors) + Mimi RT encode
GPU ~0.3 h; D3 generations GPU ~1-2 h. Total v4+D3 ~2-3 GPU-h —
inside the ~165 GPU-h residue with wide margin.

## Explicit non-goals

No PT gate changes. No pooled multi-language lock. No words[] as
gate. No recognizer training in v4 (instruments are lv60/pretrained;
a new recognizer is a separate pre-registration if floors fail).
