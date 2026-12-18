You are an independent READ-ONLY implementation reviewer for the UPB project. Read the actual source and tests in this workspace (deny rules enforce read-only). Do not edit anything.

SUBJECT: experiments/prosody/eos_repair.py (deployed sha 1671dd29...) + tests/test_eos_repair.py (77 tests). This implements a fail-closed EOS-head refit tool (diagnose/fit/validate/export/pipeline subcommands).

CONTEXT: Neon High review #6c (2026-12-17) returned BLOCKED with items B1-B7 (each PARTIAL): B1 uncovered-regime hard-reason precedence + allow-inconclusive-candidate hiding proven harm; B2 dedup keys/cluster aggregation; B3 coverage false scope + held-out guardrail; B4 export bindings; B5 typo'd regime names + pipeline pathology kinds (caps_eq>0.10 mismatch); B6 bias-only safety + choose_shift alignment (0.65 unjudged share) + monotone CP ceiling + deduped pooled fit + precedence; B7 diagnose floor + pathology kinds. A surgical fix pass was then applied (commit "Apply Neon 6c surgical gate fixes"). Neon #10 later flagged a possible pooled-aggregation anomaly on real data (pooled n_unique_judged=26 while per-regime sums were 58, with hard_fail_reasons empty despite per-regime premature harm) — treat this as a hypothesis to verify in code, not a fact.

YOUR TASKS:
1. For EACH of B1-B7: state whether the current code FIXES it, with file:line evidence and the exact condition that now fires. Quote the governing code.
2. Adversarial silent-PASS hunt: enumerate every code path that can emit PASS or an exportable candidate; for each, try to construct a concrete input pattern (regime coverage, denominators, dedup collisions, pooled aggregation, shift choice) that yields PASS despite proven harm or uncovered pathology. The pooled aggregation path gets specific attention.
3. Determinism/dedup: verify dedup keying (language, filename?), cluster aggregation, choose_shift tie-breaking determinism, and that CP/monotone ceilings are applied as claimed.
4. Test adequacy: for each fix, name the test that would FAIL on the pre-fix code (read tests/test_eos_repair.py; flag any fix with no discriminating test).
5. Verdict per item (FIXED / PARTIAL / REGRESSED / UNVERIFIABLE) + overall: APPROVE-FOR-EXPERIMENTAL-USE / FIX-FIRST with the minimal blocking list. The tool must stay fail-closed: any silent-PASS path is blocking.

Classify measured code facts vs hypotheses. Be specific: line numbers, condition expressions, counterexamples.
