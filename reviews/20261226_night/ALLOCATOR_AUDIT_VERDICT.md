# Allocator audit verdict — real manifest (dgx1, 2026-12-26 night)

Worker outputs: `~/upb/reviews/20261226_night/allocator_audit_out/`
(copied key reports to this repo dir). Inputs hashed in
`input_sha256.txt`; candidate `replay_plusar.jsonl` 3381 rows,
config KAEJ2AR2-S23 (steps=1000, batch=8, donor_share=0.25, D=6000,
max_replay_rows=4000 — config_check PASS).

## Defects found and fixed during audit (coordinator, tested)

1. **Phase-ordering bug (real-manifest finding).** Speaker repair
   (Phase B) was unreachable whenever any context shortfall remained:
   greedy stalled at 15 rows with 5 speaker deficits. Fixed:
   Phase B now runs regardless; regression test
   `test_speaker_repair_not_masked_by_context_shortfall`. After fix:
   25 rows, sole deficit = ǃ context.
2. **Structural context infeasibility.** All 10 ǃ candidate holders
   (xh only) are word_medial → global context_classes_min=2
   unsatisfiable by construction (census-verified). Fixed by
   per-capability `context_classes_min` override (schema + tests);
   audited table v3 sets ǃ override=1 with recorded reason. Tone
   proxies á/à have ZERO holders in the manifest (Tier-D entries
   removed in audited table, diff recorded) — tone supervision is not
   expressible in this pool's IPA spelling.

## Results (audited table v3, 29 caps, Σm=1865 ≤ D=6000)

- **Allocator: feasible, 22-row pool** (ar 6 rows/1636.4 expected
  draws; de/hi/pt/xh 4 rows/1090.9 each; en/it/yo/sw/cs/es omitted).
  Cross-check (a): exposure_replay expected_hits on the pool matches
  allocator report exactly for all 29 caps.
- **Proportional (S72-10 pool, 3381 rows) fails 4 Tier-D minima**
  (census holders × D/3381): ðˤ 44.4<60, ǀ 24.8<60, ǁ 19.5<60,
  ǃ 17.7<60. Minima discriminate.
- **Uniform-per-language: infeasible** (ðˤ 38.96<60 at best k in cap).

Decision rules (ALLOCATOR_AUDIT_PLAN §4): (a) PASS · (b) PASS — no
omitted language is sole carrier of any Tier cap (sole carriers:
ar{ħ,ʕ,dˤ,sˤ,tˤ,ðˤ}, de{ç}, pt{ɐ̃}, hi{ɖ,ɳ,ʈ,ʂ}, xh{ǀ,ǁ,ǃ} — all
included) · (c) PASS (1636 ≥ 575) · **(d) FAIL** max|frame−row
divergence 0.153 > 0.05 (proportional also 0.188) · **(e) FAIL**
repetition 6000/22 = 272.7 epochs/row vs ≤3.0 · (f) exposure_contract
pre-train not run.

## Verdict

Allocator pool is **diagnostic-only, NOT a training candidate** under
the pre-registered rules. The greedy minima formulation collapses to
a micro-pool on real data (confirming the Neon sims critique:
minima-only allocation ignores repetition/diversity). The audit's
positive products: (1) two allocator defects found+fixed with
regression tests (23→24 tests); (2) measured binding minima —
proportional replay under-exposes ðˤ/clicks at D=6000, priced exactly;
(3) uniform-per-language refuted on this manifest. Next formulation
(preregister before any training): minima + repetition cap
(pool rows ≥ D/3) or unique-rows-per-capability floors; cross-lingual
trait-protection test (Neon Q2.3.2) remains the decisive GPU
experiment and is NOT queued tonight ahead of ka frontier/plasticity.

Allocator code changes this audit: phase-ordering fix + per-capability
context override (tests/test_replay_allocator.py, 24 passed).
