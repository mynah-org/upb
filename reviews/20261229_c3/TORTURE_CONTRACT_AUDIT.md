# Torture battery contract audit (2026-12-29, Mac-local)

Scope: TORTURE_SPEC.md + torture_build.json + torture_readout.py
vs the permanent-contract requirements. Panel file itself lives on
dgx1 (staging-night28/panel_torture.jsonl); build stats are local.

## Panel (308 items)
- Languages: ar 32, cs 23, de 28, en 30, es 30, hi 30, it 28, pt 16,
  rw 10, sw 21, xh 30, yo 30. Thin cells: rw 10, pt 16 (per-language
  zero-failure claims unsupported — spec already says so).
- Slices: preserve_base 202, long10 103, coda_voiceless 33,
  fresh_test 44, ar_powered 32, fresh_pt 16, fresh_long 14,
  pause12 6, repeat_word 6. Gaps vs §7 brief: pause12/repeat_word
  only 6 items each (token coverage for pause/repetition gates);
  no dedicated geminate/long-vowel slice (covered incidentally via
  preserve/ar rows); no quiet-final-fricative slice beyond
  coda_voiceless 33.
- Prompt validity (found LAN-side 2026-12-29): 102/308 rows lacked
  resolvable prompt_audio (es/it/de/pt); repaired by convention
  (mls23split 40, ebtrim 2, mls23prompt 60). Contract fix for LAN:
  panel build must assert every row's prompt_audio exists at build
  time (fail-closed), and the receipt must record prompt source per
  row (heterogeneous sources are a provenance wart to keep visible).
- Reference completeness: rows carry duration/audio/ipa; reference
  TRAIL is whatever the human recording has (not trimmed to a
  canonical ending) — served-trail estimator compares against
  generated-audio activity only, so reference trailing silence does
  not contaminate the metric. OK.

## Counting clarity (brief §7)
308 items × 2 seeds × 2 arms = 616 generations PER ARM, 1232 total.
Queue PASS = execution completeness only; scientific gates are
adjudicated from torture_readout output (as done: gates 2/3 FAIL
despite 4/4 PASS entries).

## Readout coverage vs contract list
Measured by torture_readout.py: raw+served trail distributions
(p50/90/95/99/max, >1/>2/>5 s) overall + per language; reasons
(native_eos/controller_silence/FAILED_BOUNDED); activity cuts with
item lists; item-level any-seed rates + rule-of-three bound.
NOT measured (gaps to close at LAN, ranked):
1. Premature-stop / omission / repetition / babble labels: only
   manual CTC adjudication of cuts (done once, 33 cuts). Need a
   standing adjudication step (segment CTC + expected-tail overlap,
   as in cut_adjudicate_*.py) wired into the readout, with
   content-cut vs babble-cut classes reported separately.
2. Recovery attempts: v1 controller has no recovery path; C3 adds
   RECOVERY states — readout must count recovery entries/exits and
   UNcertain endings as explicit failures, never successes.
3. Retention + naturalness gates: not part of torture run (by
   design separate), but release adjudication must join them
   explicitly (battery probe cells + listening).
4. Serving overhead: unmeasured (controller CPU time/frame, TTFA).
   Measure in C3 live smoke.
5. Stop latency: served trail is the proxy (end-of-speech to stop);
   keep reporting raw vs served separately (already done).

## Thresholds
Frozen as registered (trail>2s target 0 observed; p95 < ~0.8s;
no material premature increase). v1 failed p95 (1.04s, structural
hangover floor) and cuts (1.79%). Any threshold change must be
prospective + independently justified BEFORE candidate runs
(C3 evaluation inherits these gates unchanged).

## Statistical unit
Item-clustered (any-seed item rate + rule-of-three at item level)
is correct; per-generation rates reported alongside. Zero observed
failures at n=308 items bounds item-level rate ≤ ~0.97% (95%), not
zero — keep this wording in all release claims.
