# §59 Stage-0 CPU audits (0 GPU-h, 2026-12-20)

Prerequisite audits from Neon #14 Q1/Q2. All MEASURED on repo/worker
artifacts unless labelled DOCUMENTED estimate.

## 1. q token-hit overlap and score distributions

Token files `../20261219_step5read/{a1,a2,arfs0}_tokens.jsonl`
(source=cv17 rows; marked members; key = item+phone+position+occurrence
index in marked-file order):

- q|k hits: A1 13, A2 13, **overlap 7** (6 A1-only, 6 A2-only). The two
  arms do not merely recover the same easy subset.
- q|k marked-token probe scores: ARFS0 mean −12.85 / median −14.16;
  A1 −6.99 / −8.92; A2 −6.08 / −4.03. Plain (k) tokens: ≈ −12.4/−12.5
  (ARFS0), −12.42/−12.46 (A1), −11.92/−13.37 (A2). Both arms shift the
  marked distribution right by ~5–9 points but the medians remain far
  below the frozen threshold 0 — partial separation (AUC 0.66/0.70),
  not a threshold artifact.
- ʕ|ħ hits: 58/58, overlap 54. Marked scores ≈ +16.8 mean both arms vs
  plain ≈ −17 — separation retained with margin.

## 2. PT Ins/Del/Sub decomposition (recognizer token space)

Levenshtein ops on hyp/ref token lists in staged PT500 recognition
files (dgx `/tmp/step5read/{a1,a2}`, `/tmp/step4read/files`);
totals cross-check pooled ΔPER × refTok exactly:

| arm | ins | del | sub | Δ vs parent (ins/del/sub) | short-hyp items (<0.8×ref) |
|---|---|---|---|---|---|
| PARENT | 116 | 610 | 2173 | — | 0 |
| STEP4 | 132 | 631 | 2205 | +16/+21/+32 | 0 |
| A1 | 161 | 639 | 2219 | +45/+29/+46 | 0 |
| A2 | 172 | 647 | 2363 | +56/+37/**+190** | 0 |

Reading: A2's PT erosion is substitution-dominated (190/283 excess
edits); A1's is spread. No truncated hypotheses in any arm (hyp token
totals ≈ parent) — PT bulk failure is phonetic drift in recognizer
space, not early-stop truncation. Deletion counts rise modestly in all
continuations vs parent (shared direction, small).

## 3. Expected [q] training exposures (DOCUMENTED densities × config)

Configs (worker train dirs): batch_size 8, donor_share 0.25 →
≈2 donor rows/step. Natural pool: 10,074 rows, 6,690 q occurrences in
4,872 rows (0.664 occ/row). Enriched slice: 6,000 q-row draws (with
replacement) + 2,074 k + 2,000 h of 10,074 rows (receipt sha
`0ed4037e…`); q-row share 0.596 → ≈0.818 occ/row drawn.

| arm | steps | donor draws | expected [q] occ. seen |
|---|---|---|---|
| step-4 natural | 500 | ~1000 | ~664 |
| A1 natural | 1000 | ~2000 | ~1328 |
| A2 enriched | 500 | ~1000 | ~818 |

A1 sees ~1.6× A2's expected [q] occurrences with the identical recall
(13/54) but lower FA (0.091 vs 0.164). Expected-draw arithmetic assumes
uniform donor sampling; actual sampled draws NOT verified (trainer RNG
replay not run). Replay manifest PT share: 196/3021 rows (6.5%, the
smallest language share; DE 484 = 16.0%) — basis for the B2 boost ×3
(PT 588/3413 = 17.2%, DE-level share).

## NOT verified

- Actual per-token donor draws (expected values only).
- PT decomposition is in recognizer-token space, not ground-truth phones.
- Token-hit overlap key uses marked-file occurrence order (parity vs
  ARFS0 verified in probe_delta_cluster; A1↔A2 order identical).
