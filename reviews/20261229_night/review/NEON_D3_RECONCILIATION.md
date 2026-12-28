# Neon High review of the D3 guided-EOS port — reconciliation (2026-12-28)

Reviewer: `gemini-4-neon-high`, effort high, read-only plan mode. Prompt and raw
answer in this directory (`NEON_D3_PROMPT.md`, `NEON_D3_ANSWER.txt`, 52,319-byte
bundle, marker confirmed). Verdict: **ACCEPT-WITH-CHANGES**. Every material
finding was checked against the source before adoption.

## Factual corrections to the coordinator's summary (accepted)

- `cross_null=None` is **5/18**, not 7/18 (recount of
  `factorial_readout_full.json` agrees with Neon).
- Guided margins at stop: thin (≤2 logits above −1) in 8/18, of which 5/18 are
  very thin (0.23–0.68); 10/18 have margins 2.01–7.06.
- `guided > cond > null` at stop in 15/18 items, including 8/8 thin-margin
  items: the thin margins come from low conditional logits, with CFG already
  helping. This weakens the naive "null drags guided down" story and is why
  the gradient-scale control below is mandatory.
- Unresolved question carried forward: 6/18 items stop at exactly frame 124
  (`frames=125`). No mechanism identified tonight; recorded, not acted on.

## Findings and dispositions

1. **Dropped rows supervised through fictitious guided logits — CONFIRMED
   DEFECT, fixed.** The guided term now applies only to rows with
   `keep_text & keep_voice` (the serving conditioned row), sliced like the
   `vel_null_prob` pass; with no eligible row the term is absent.
2. **Serving null-branch convention — RESOLVED against the implementation.**
   The serving recording loop (`factorial_branch_gen.py`, parity-checked
   against the serving bridge) combines `bos_before_voice` only as the null
   row: no voice, no text. The D3 pass (`keep_text=keep_voice=False`)
   matches. The r8 `vel_null_prob` convention (voice kept) is a different,
   deliberate anchor target; its docstring phrase "the unconditional branch
   that cfg serving combines" is imprecise for the voice dimension —
   recorded here, pre-existing semantics unchanged.
3. **`_false` on CUDA vs CPU elsewhere — CONFIRMED, fixed** (`keep_text.device`).
4. **`anchor_eos_ratio` denominator collapses at `eos_weight=0` — CONFIRMED,
   fixed** (denominator is now the total active EOS supervision, guided
   included).
5. **Null pass did not restore `body_rng` — CONFIRMED, fixed** (shared draws
   with the conditioned pass; stream restored afterwards).
6. **Tests passed under the `_nz = z` mutation — CONFIRMED, fixed.** New
   tests: independent manual recomputation at dropout 0 (kills aliasing),
   finite-difference gradient on `bos_emb[0]` (kills detach mutations), and
   dropped-row exclusion. 41/41 pass in `tests/test_objective3.py`.
7. **Bundle omissions (training call site, eval call, calibration fields) —
   bundle gap, verified locally:** the training step passes
   `guided_weight/guided_cfg`; dev-eval stays guided-off by default;
   `anchor_calibration.json` now records `guided_eos_weight`, `guided_cfg`,
   `eos_guided`, `eos_null`. `eos_null` (detached unconditional BCE) is now
   reported every guided step.
8. **Sign-inverted null gradient (risk) — accepted as the defined D3 arm**,
   monitored via `eos_null` telemetry and a post-pilot factorial capture.
   A detached-null variant is a different hypothesis, not tonight's arm.
9. **`0.0 * eos_loss` graph attachment — fixed; `eos_weight` validated.**
10. **Resume lock on `guided_cfg` when inactive — accepted** (fail-closed).

## Pilot design changes adopted (see stage0/PILOT_M0_PREREG.md)

- Gradient-scale confounder is real: at cfg=2, `guided_eos_weight=0.1`
  applies ×2 gradient to the conditional logit. The pilot therefore runs
  **three** matched arms: C0 (`eos_weight=0.1`), C2 (`eos_weight=0.2`, plain,
  the scale-matched tie-breaker), D3 (`eos_weight=0`,
  `guided_eos_weight=0.1`, `guided_cfg=2.0`). D3 is credited only if it beats
  both controls on the pre-registered endpoint.
- Rejection criteria adopted from Neon Q3 (tail improvement required,
  operating-point/Pareto check, collateral-degradation check, C2 tie-break).
